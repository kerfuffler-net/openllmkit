"""Provider HTTP transport.

Extracted from :class:`llmkit.provider.LLMProvider`: this is the single
home for "how we talk to the network." The provider keeps its identity
(``provider_key``), its config (the timeout knobs), the overridable error
policy (``_http_error`` / ``_error_code_and_message``), the model catalog
concerns, and the template methods; the transport owns the httpx
Client/AsyncClient pair and the raw wire operations that operate on it.

The transport holds a back-reference to the provider (for
``provider_key``, logging, and reading ``timeout`` at client-creation
time) and owns:

- the sync ``httpx.Client`` — created exactly once via :meth:`init_client`
  (validate-then-allocate).
- the async ``httpx.AsyncClient`` — created lazily on first async use
  (double-checked under a lock); sync-only usage never allocates one.
- the raw wire ops: :meth:`post`, :meth:`get`, :meth:`apost`.
- :meth:`parse_json` (JSON decode + top-level-object shape check).
- the sync bridge: :meth:`run_sync` (a cached per-thread ``asyncio.Runner``) and
  :meth:`sync_post_coro` (a coroutine wrapper around the sync :meth:`post`).
- :meth:`close` / :meth:`aclose` (each closes only its own client).

Import note: :class:`LLMProvider` is imported under ``TYPE_CHECKING`` only,
so there is no runtime circular import (provider.py imports this module at
runtime; this module never imports provider.py at runtime).
"""

from __future__ import annotations

from typing import Literal

import asyncio
import contextlib
import json
import ssl
import threading
import weakref
import time
from collections.abc import Iterator
from typing import Any, TYPE_CHECKING, Coroutine, TypeVar

T = TypeVar("T")

from llmkit.errors import LLMKitProviderError

if TYPE_CHECKING:
    import httpx

    from llmkit.provider import LLMProvider


# How long close()/aclose() wait for in-flight operations to finish
# before proceeding. A straggler that slips past the timeout surfaces
# its own error at the next wire op.
DRAIN_TIMEOUT_S = 5.0

# The client-construction fallback for an unset ``timeout`` knob
# (the provider's documented default). httpx reads an explicit
# Timeout(None) as NO timeout on connect/read/write/pool; the
# documented face is "the transport default applies", so None
# resolves here instead of reaching httpx raw.
DEFAULT_TIMEOUT_S = 300.0


def _close_runner_at_exit(
    runners: dict[int, tuple[threading.Thread, asyncio.Runner]],
    lock: threading.Lock,
) -> None:
    """The cache backstop's body: close every cached Runner (and its
    event loop) when the owning transport becomes unreachable. Silent
    by design: the provider's logger is already unreachable here."""
    with lock:
        entries = list(runners.values())
        runners.clear()
    for _th, rn in entries:
        with contextlib.suppress(Exception):
            rn.close()


class ProviderTransport:
    """Owns the httpx Client/AsyncClient pair and the raw wire ops.

    Constructed by ``LLMProvider.__init__`` as ``self._transport``. See the
    module docstring for the full ownership split. The private attributes
    ``_client`` / ``_async_client`` are the owned state; the public
    :meth:`client` / :meth:`async_client` accessors are the only sanctioned
    way to reach them (they enforce "created exactly once" and "lazy async").
    """

    def __init__(self, provider: "LLMProvider") -> None:
        self._provider = provider
        self._client: "httpx.Client | None" = None
        self._async_client: "httpx.AsyncClient | None" = None
        self._async_client_lock = threading.Lock()
        # The event loop the async client first ran on (None until used in a loop)
        self._async_client_loop: "asyncio.AbstractEventLoop | None" = None
        # In-flight operation leases, one counter per client kind.
        self._ops_cond = threading.Condition()
        self._ops: dict[str, int] = {"sync": 0, "async": 0}
        # One cached asyncio.Runner per calling thread (a single shared
        # Runner would serialize concurrent sync calls); close() closes them.
        self._runners: dict[int, tuple[threading.Thread, asyncio.Runner]] = {}
        self._runners_lock = threading.Lock()
        # The GC backstop: a provider abandoned without close() keeps
        # its per-thread Runner (and its event loop) alive to the end
        # of the process. The finalizer closes every cached Runner the
        # moment the transport becomes unreachable.
        self._runners_finalizer = weakref.finalize(
            self, _close_runner_at_exit, self._runners, self._runners_lock,
        )
        # init_client's exactly-once is a race under concurrency (two
        # calls both pass the None check and double-allocate the
        # client): the guard's check and set share one critical
        # section under this lock.
        self._init_lock = threading.Lock()
        # close()/aclose() flip these; the accessors refuse a closed
        # client instead of handing back a dead handle (the lazy async
        # accessor would otherwise silently re-create one).
        self._sync_closed = False
        self._async_closed = False

    # -- sync client lifecycle ------------------------------------------------

    def init_client(self, *, client: "httpx.Client | None" = None) -> None:
        """Create (or adopt) the sync HTTP client.

        Called by the provider AFTER its provider-specific validation has
        succeeded. Adopting a pre-built *client* keeps the API-key and
        base-URL config on the provider (as before) while letting the
        transport own the lifecycle. Calling twice raises: the client is
        created exactly once per provider instance.
        """
        import httpx
        from llmkit.errors import LLMKitConfigurationError

        with self._init_lock:
            # The exactly-once check and the allocation share ONE
            # critical section: a concurrent second call refuses typed
            # instead of double-allocating a client (a leaked pool)
            # behind the first caller's back.
            if self._client is not None:
                raise LLMKitConfigurationError(
                    f"{type(self._provider).__name__}.transport.init_client "
                    "called twice; the sync HTTP client is created exactly once"
                )
            self._client = (
                client
                if client is not None
                else httpx.Client(
                    timeout=self._provider.timeout
                    if self._provider.timeout is not None
                    else DEFAULT_TIMEOUT_S
                )
            )

    def client(self) -> "httpx.Client":
        """Return the sync HTTP client, or raise if it was never created.

        Real providers call :meth:`init_client` at the end of their
        ``__init__`` (validate-then-allocate), so this only
        raises for a provider that forgot to initialize its transport -- a
        construction bug that should fail loudly on the first request rather
        than at close() time.
        """
        from llmkit.errors import LLMKitConfigurationError, LLMKitLifecycleError

        if self._client is None:
            raise LLMKitConfigurationError(
                f"{type(self._provider).__name__} has no sync HTTP client; "
                "transport.init_client() was never called during construction"
            )
        if self._sync_closed:
            raise LLMKitLifecycleError(
                f"{type(self._provider).__name__} sync HTTP client is closed; "
                "build a new provider for fresh connections"
            )
        return self._client

    # -- async client lifecycle (lazy) ----------------------------------------

    def async_client(self) -> "httpx.AsyncClient":
        """Return the async HTTP client, creating it on first use.

        The async client is lazy. Sync-only usage never allocates an
        ``httpx.AsyncClient`` connection pool. Creation is double-checked
        under ``_async_client_lock`` so concurrent first-time async callers
        don't race.
        """
        from llmkit.errors import LLMKitLifecycleError

        if self._async_closed:
            raise LLMKitLifecycleError(
                f"{type(self._provider).__name__} async HTTP client is "
                "closed; build a new provider for fresh connections"
            )
        if self._async_client is None:
            import httpx
            with self._async_client_lock:
                if self._async_client is None:
                    self._async_client = httpx.AsyncClient(
                        timeout=self._provider.timeout
                        if self._provider.timeout is not None
                        else DEFAULT_TIMEOUT_S
                    )
        self._check_loop_binding()
        return self._async_client

    def _check_loop_binding(self) -> None:
        """An httpx.AsyncClient is bound to the event
        loop it first ran on. Record that loop on first in-loop use and refuse
        a different one with a named cause and cure, instead of the raw
        'Event loop is closed' from deep inside httpx/anyio. No silent rebuild.
        """
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            return  # constructed/probed outside a loop: nothing to bind yet
        with self._async_client_lock:
            bound = self._async_client_loop
            if bound is None:
                self._async_client_loop = running
                return
        if bound is not running:
            from llmkit.errors import LLMKitConfigurationError
            raise LLMKitConfigurationError(
                "this async llmkit client is bound to the event loop it first "
                "ran on (httpx connection pools cannot cross event loops), but "
                "it was used from a different event loop. Create a new client "
                "per event loop (e.g. one per asyncio.run())."
            )

    # -- operation leases -------------------------------------------------

    @contextlib.contextmanager
    def lease(self, kind: Literal["sync", "async"]) -> Iterator[None]:
        """Hold an operation lease (``"sync"`` or ``"async"``) for the duration."""
        with self._ops_cond:
            self._ops[kind] += 1
        try:
            yield
        finally:
            with self._ops_cond:
                self._ops[kind] -= 1
                self._ops_cond.notify_all()

    def _drain(self, kind: str, timeout: float = DRAIN_TIMEOUT_S) -> bool:
        """Wait up to ``timeout`` for ``kind`` leases to drain; True if drained."""
        deadline = time.monotonic() + timeout
        with self._ops_cond:
            while self._ops[kind] > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._provider._log.warning(
                        "closing with %d in-flight %s operation(s) after %.1fs drain",
                        self._ops[kind], kind, timeout,
                    )
                    return False
                self._ops_cond.wait(left)
        return True

    # -- raw wire ops ----------------------------------------------------------

    def _wrap_transport_error(self, provider_key: str, e: Exception) -> LLMKitProviderError:
        """Map a raw transport exception to :class:`LLMKitProviderError`.

        The single home of the wire-op error wrap: connection refused,
        DNS failure, TLS error, timeout, or reset raises raw
        ``httpx.HTTPError`` by default; we map it to the library's typed
        hierarchy so consumers that catch ``LLMKitError`` see every
        failure. ``ssl.SSLError`` is typed too: the async httpx path can
        leak a raw one on a mid-read TLS failure; type it so the retry
        classifier sees it.
        """
        return LLMKitProviderError(
            provider_key, None, f"transport error: {e}"
        )

    # The public, single byte home for every error-body read bound: the
    # non-streaming parse (provider._RESPONSE_BODY_MAX_BYTES), the stream
    # templates (stream_template._LIMITED_ERROR_BODY_BYTES), and the
    # byte-bound pin read this class attribute -- both modules import
    # this one; the reverse would cycle. The private spelling stays as
    # an alias for existing readers.
    ERROR_BODY_MAX_BYTES: int = 262144
    _ERROR_BODY_MAX_BYTES = ERROR_BODY_MAX_BYTES

    @staticmethod
    def _error_headers(resp: "httpx.Response") -> dict[str, str]:
        """The diagnostic header family for the rebuilt error response:
        the ORIGINAL headers ride (Retry-After, X-RateLimit-*, provider
        diagnostics -- the mapper docstrings point callers here), with
        content-length dropped: httpx recomputes it for the bounded
        body and a stale original would lie about the rebuild, and
        content-encoding dropped beside it: the bounded read walks
        iter_bytes, whose chunks are already-decoded body bytes, so a
        copied encoding face would make httpx decode plaintext a
        second time and raise."""
        raw_headers = getattr(resp, "headers", None)
        if not raw_headers:
            return {}
        try:
            return {
                key: value for key, value in raw_headers.items()
                if key.lower() not in ("content-length", "content-encoding")
            }
        except Exception:
            # A double may carry a non-mapping headers face: the
            # honest degrade is no headers (status + body only).
            return {}

    def _bounded_error_read(self, resp: "httpx.Response") -> "httpx.Response":
        """Read a 4xx body incrementally up to the collar bound, discard the
        remainder, and rebuild a public-face ``httpx.Response``.

        The send went out in stream mode, so nothing is buffered until this
        read. The bound is enforced mid-stream: at the bound the loop stops
        and ``close()`` releases the connection without draining the rest.
        A response whose ``iter_bytes`` is not a live stream raises
        RuntimeError; the honest degrade is an empty rebuilt body, which
        the error mappers already handle via the status-line fallback.
        The rebuild carries the original headers minus content-length
        and content-encoding (``_error_headers``): Retry-After and the
        rate-limit family survive the rebuild, while content-length is
        always rebuilt fresh -- a stale value would lie about the
        bounded body.
        """
        import httpx

        try:
            request = resp.request
        except (AttributeError, RuntimeError):
            # httpx raises RuntimeError (not AttributeError) when the
            # request face was never set; doubles may carry either face.
            request = None
        bound = self._ERROR_BODY_MAX_BYTES
        buf = bytearray()
        try:
            for chunk in resp.iter_bytes():
                # one oversized chunk must never live fully in memory
                buf.extend(chunk[: bound - len(buf)])
                if len(buf) >= bound:
                    break
            status = resp.status_code
        except RuntimeError:
            status = resp.status_code
        finally:
            resp.close()
        return httpx.Response(
            status, headers=self._error_headers(resp), content=bytes(buf),
            request=request,
        )

    async def _bounded_error_aread(self, resp: "httpx.Response") -> "httpx.Response":
        """Async twin of :meth:`_bounded_error_read` (aiter_bytes/aclose);
        same header face -- the rebuild carries the original headers
        minus content-length and content-encoding."""
        import httpx

        try:
            request = resp.request
        except (AttributeError, RuntimeError):
            # see _bounded_error_read: RuntimeError is the httpx face
            request = None
        bound = self._ERROR_BODY_MAX_BYTES
        buf = bytearray()
        try:
            async for chunk in resp.aiter_bytes():
                # one oversized chunk must never live fully in memory
                buf.extend(chunk[: bound - len(buf)])
                if len(buf) >= bound:
                    break
            status = resp.status_code
        except RuntimeError:
            status = resp.status_code
        finally:
            await resp.aclose()
        return httpx.Response(
            status, headers=self._error_headers(resp), content=bytes(buf),
            request=request,
        )

    def post(self, url: str, **kwargs: Any) -> "httpx.Response":
        """POST wrapping transport failures in LLMKitProviderError.

        Connection refused, DNS failure, TLS error, timeout, or reset raises
        raw ``httpx.HTTPError`` by default; we map it to the library's typed
        hierarchy so consumers that catch ``LLMKitError`` see every failure.

        A real httpx client rides the stream-mode collar: the request goes
        out unbuffered (build_request + send(stream=True)) and the body is
        read exactly once here -- a 2xx is read whole (the caller's parse
        sees the same bytes it always has), a 4xx is read under
        ``_ERROR_BODY_MAX_BYTES`` with the rest discarded, so a hostile
        endpoint's oversized error body never buffers past the collar.
        A client face without the stream seam (a double exposing only
        ``post``, an unawaitable async ``send``, or a response whose
        status is not an integer) rides the legacy buffered call; the
        status probe closes an opened response first, so no transport
        connection leaks. That fallback carries no byte collar: a
        caller-supplied client face without the seam buffers a hostile
        error body whole (``_ERROR_BODY_MAX_BYTES`` never reads it).
        Only real httpx traffic is bound.
        """
        import httpx

        try:
            with self.lease("sync"):
                client = self.client()
                if hasattr(client, "build_request") and hasattr(client, "send"):
                    request = client.build_request("POST", url, **kwargs)
                    resp = client.send(request, stream=True)
                    status = getattr(resp, "status_code", None)
                    if isinstance(status, int):
                        if status >= 400:
                            return self._bounded_error_read(resp)
                        resp.read()
                        return resp
                    # Not a readable status face: close the probed stream
                    # before the legacy buffered resend (no leak).
                    resp.close()
                return client.post(url, **kwargs)
        except (httpx.HTTPError, ssl.SSLError) as e:
            # The wrap (type + message) is _wrap_transport_error's contract.
            raise self._wrap_transport_error(
                self._provider.provider_key, e
            ) from e

    def get(self, url: str, **kwargs: Any) -> "httpx.Response":
        """GET wrapping transport failures in LLMKitProviderError.

        Spec 091/092: the stream-mode collar bounds every wire read --
        the request goes out unbuffered (build_request + send(stream=True))
        and the body is read exactly once here: a 2xx is read whole (the
        caller's parse sees the same bytes it always has), a 4xx is read
        under ``_ERROR_BODY_MAX_BYTES`` with the rest discarded, so a
        hostile endpoint's oversized error body never buffers past the
        collar. A client face without that seam rides the legacy buffered
        ``get`` unchanged -- no byte collar there (a hostile error body
        buffers whole on that face).
        """
        import httpx

        try:
            with self.lease("sync"):
                client = self.client()
                if hasattr(client, "build_request") and hasattr(client, "send"):
                    request = client.build_request("GET", url, **kwargs)
                    resp = client.send(request, stream=True)
                    status = getattr(resp, "status_code", None)
                    if isinstance(status, int):
                        if status >= 400:
                            return self._bounded_error_read(resp)
                        resp.read()
                        return resp
                    # Not a readable status face: close the probed stream
                    # before the legacy buffered resend (no leak).
                    resp.close()
                return client.get(url, **kwargs)
        except (httpx.HTTPError, ssl.SSLError) as e:
            # The wrap (type + message) is _wrap_transport_error's contract.
            raise self._wrap_transport_error(
                self._provider.provider_key, e
            ) from e

    async def apost(self, url: str, **kwargs: Any) -> "httpx.Response":
        """Async POST wrapping transport failures in LLMKitProviderError.

        Spec 092: async transport helper. Uses the lazy async client, created
        on first async use.

        A real httpx client rides the stream-mode collar: the request goes
        out unbuffered (build_request + send(stream=True)) and the body is
        read exactly once here -- a 2xx is read whole (the caller's parse
        sees the same bytes it always has), a 4xx is read under
        ``_ERROR_BODY_MAX_BYTES`` with the rest discarded, so a hostile
        endpoint's oversized error body never buffers past the collar.
        A client face without that seam rides the legacy buffered ``post``
        unchanged -- no byte collar there (a hostile error body buffers
        whole on that face).
        """
        import inspect
        import httpx

        try:
            with self.lease("async"):
                client = self.async_client()
                if hasattr(client, "build_request") and inspect.iscoroutinefunction(
                    getattr(client, "send", None)
                ):
                    request = client.build_request("POST", url, **kwargs)
                    resp = await client.send(request, stream=True)
                    status = getattr(resp, "status_code", None)
                    if isinstance(status, int):
                        if status >= 400:
                            return await self._bounded_error_aread(resp)
                        await resp.aread()
                        return resp
                    # Not a readable status face: close the probed stream
                    # before the legacy buffered resend (no leak).
                    await resp.aclose()
                return await client.post(url, **kwargs)
        except (httpx.HTTPError, ssl.SSLError) as e:
            # The wrap (type + message) is _wrap_transport_error's contract.
            raise self._wrap_transport_error(
                self._provider.provider_key, e
            ) from e

    # -- JSON parsing -----------------------------------------------------------

    def parse_json(self, resp: "httpx.Response") -> dict[str, Any]:
        """Parse a JSON response, wrapping JSONDecodeError in LLMKitProviderError.

        Also validates the top-level shape is a JSON object: a provider
        that returns an array or scalar is a protocol violation -- fail loud
        with a LLMKitProviderError at the boundary rather than letting the caller
        crash on ``data["choices"]``.
        """
        from llmkit.errors import LLMKitMalformedResponseError, LLMKitProviderError

        try:
            data = resp.json()
        except json.JSONDecodeError as e:
            raise LLMKitMalformedResponseError(
                self._provider.provider_key, resp.status_code,
                f"Invalid JSON response: {e}",
            ) from e
        except RecursionError as e:
            # A hostile body can nest past the reader's recursion
            # budget: the same typed door, never a raw escape.
            raise LLMKitMalformedResponseError(
                self._provider.provider_key, resp.status_code,
                f"JSON response exceeds the parser's recursion depth: {e}",
            ) from e
        except UnicodeDecodeError as e:
            # An invalid-UTF-8 body (broken proxy, hostile endpoint)
            # surfaces as a decode error from resp.json()'s text path:
            # the same typed door, never a raw escape.
            raise LLMKitMalformedResponseError(
                self._provider.provider_key, resp.status_code,
                f"JSON response is not valid UTF-8: {e}",
            ) from e
        if not isinstance(data, dict):
            raise LLMKitProviderError(
                self._provider.provider_key, resp.status_code,
                f"Expected a JSON object response, got "
                f"{type(data).__name__}",
            )
        return data

    # -- sync bridge -------------------------------------------------------------

    async def sync_post_coro(self, url: str, **kwargs: Any) -> "httpx.Response":
        """Async wrapper around the sync :meth:`post` for the sync bridge.

        Lets the single async orchestrator (``_aop_*``) be driven from a sync
        caller without allocating an async httpx client: the injected ``post``
        callable is this coroutine, which simply calls the sync :meth:`post`.
        """
        return self.post(url, **kwargs)

    def run_sync(self, coro: "Coroutine[Any, Any, T]") -> T:
        """Run an async orchestrator from a plain (non-loop) thread.

        ``coro`` is the (already-constructed) coroutine of one of the async
        orchestrators, typed by its awaited result: the return rides the
        coroutine's own type, so the orchestrator's declared return type IS
        the bridge's return type and no caller-side cast is needed.

        The single bridge between the sync public surface and the one
        async-shaped source of truth. The coroutine runs on the calling
        thread's cached ``asyncio.Runner`` (see ``_thread_runner``): the
        loop is created once per thread and reused across calls, so
        no per-call loop setup pays against the LLM call itself; a
        provider abandoned without close() has its cached Runner closed
        by the instance finalizer, so the loop never outlives the
        provider to the end of the process.

        Raises a clear ``LLMKitConfigurationError`` if called from inside a
        running event loop (a sync public method must not be called from an
        ``async def``; use the ``a*`` method instead). This is the
        ``asyncio.run`` constraint, made explicit.
        """
        from llmkit.errors import LLMKitConfigurationError, LLMKitLifecycleError

        if self._sync_closed:
            raise LLMKitLifecycleError(
                f"{type(self._provider).__name__} transport is closed; "
                "build a new provider for fresh connections"
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass  # no running loop: plain thread, safe to run the bridge.
        else:
            raise LLMKitConfigurationError(
                "A sync llmkit method was called from inside a running event "
                "loop. Use the async method (the ``a``-prefixed variant, e.g. "
                "``await client.acomplete(...)``) from the loop, or call the "
                "sync method from a plain (non-loop) thread."
            )
        with self.lease("sync"):
            # Acquired INSIDE the lease: a concurrent close() then
            # drains this lease before it closes any Runner -- the
            # runner cannot be closed mid-run() within the
            # DRAIN_TIMEOUT_S drain window; past it, close() proceeds
            # per the documented straggler degrade. run_sync and close
            # share the lease/drain contract as their one ordering.
            runner = self._thread_runner()
            return runner.run(coro)

    def _thread_runner(self) -> asyncio.Runner:
        """The calling thread's cached Runner; prunes runners of dead threads."""
        me = threading.current_thread()
        with self._runners_lock:
            for tid, (th, rn) in list(self._runners.items()):
                if not th.is_alive():
                    del self._runners[tid]
                    with contextlib.suppress(Exception):
                        rn.close()
            entry = self._runners.get(me.ident or 0)
            if entry is None:
                entry = (me, asyncio.Runner())
                self._runners[me.ident or 0] = entry
            return entry[1]

    def _close_runners(self) -> None:
        with self._runners_lock:
            runners = list(self._runners.values())
            self._runners.clear()
        for _th, rn in runners:
            try:
                rn.close()
            except Exception:
                self._provider._log.warning("error closing cached Runner", exc_info=True)

    # -- lifecycle -----------------------------------------------------------------

    def held_async_client(self) -> "httpx.AsyncClient | None":
        """The async client IF one is LIVE (non-allocating).

        Unlike the lazy ``async_client()`` method call, this NEVER
        creates a client: sync-only usage reads as ``None``, and a
        client already closed by :meth:`aclose` reads as ``None`` too
        (a closed client is not a held resource).
        """
        if self._async_closed:
            return None
        return self._async_client

    def close(self) -> None:
        """Close the sync HTTP client. No-op when it was never created.

        Does NOT touch the async client. If an async client exists, it must be
        closed from an async context via :meth:`aclose` (``httpx.AsyncClient.
        aclose()`` is a coroutine and cannot be awaited from sync code without
        a running loop). Each of close/aclose closes only its own client, so a
        provider shared between a sync and an async client keeps the other
        client alive.
        """
        self._drain("sync")
        self._close_runners()
        if self._client is None:
            return
        try:
            self._client.close()
        except Exception:
            self._provider._log.warning(
                "error closing sync HTTP client", exc_info=True
            )
        # The closed client object stays in place (inspectable); the
        # accessors refuse closed handles via the flag.
        self._sync_closed = True

    async def aclose(self) -> None:
        """Close the async HTTP client (if one was created).

        Does NOT touch the sync client -- see :meth:`close`. If the async
        client was never created (sync-only usage), this is a no-op.

        Logs exceptions at WARNING instead of silently swallowing them:
        cleanup should never raise, but if it does we want it visible in logs.
        """
        if self._async_client is not None:
            await asyncio.to_thread(self._drain, "async")
            try:
                await self._async_client.aclose()
            except Exception:
                self._provider._log.warning(
                    "error closing async HTTP client", exc_info=True
                )
            self._async_closed = True
