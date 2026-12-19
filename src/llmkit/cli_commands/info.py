"""Informational subcommands: version, providers, models.
"""

from __future__ import annotations


from llmkit import __version__ as __llmkit_version__
from llmkit.cli_helpers.capability import chat_unsuitable_tag
from llmkit.cli_helpers.cli_call import EXIT_OK, cli_handle_error_debug
from llmkit.cli_helpers.provider_listing import provider_entry_lines
from llmkit import cli_client
from llmkit.cli_options import ModelsOptions


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_version(_opts: None) -> int:
    print(f"llmkit {__llmkit_version__}")
    return EXIT_OK


def cmd_providers(_opts: None) -> int:
    # The provider-listing loop is shared with the REPL's /providers:
    # one public home in cli_helpers.provider_listing. The subcommand
    # prints the bare entries; the slash side prepends the
    # "Providers:" header and routes them through SlashResult.messages.
    for line in provider_entry_lines():
        print(line)
    return EXIT_OK


def cmd_models(opts: ModelsOptions) -> int:
    """List the provider's models with their chat-suitability tags: build
    the client, resolve the provider (``args.provider`` or env, defaulting
    through the single DEFAULT_PROVIDER constant), materialize
    ``list_models_full`` exactly once (it may return a single-use iterator),
    print the model count, then one line per model."""
    # The builder raises typed configuration errors on a bad provider
    # config; unwrap through the shared handler like every call below.
    try:
        client = cli_client.build_client_tracked(opts.config)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    # The shared provider resolution (args.provider or LLMKIT_PROVIDER)
    # handles None and empty-string uniformly so an empty LLMKIT_PROVIDER
    # env var doesn't slip through and pass provider='' to
    # list_models_full; the "mock" default fires here, exactly where it
    # always has (the single cli_client.DEFAULT_PROVIDER constant).
    provider = cli_client.resolve_provider(opts.config) or cli_client.DEFAULT_PROVIDER
    # Routed through cli_handle_error for consistent error categorization
    # (KeyError maps to EXIT_INTERNAL_ERROR, same as other commands).
    try:
        full = client.list_models_full(provider=provider)
        # list_models_full may return a single-use iterator; the
        # count and the listing consume it twice -- materialize once.
        full = list(full)
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)
    try:
        print(f"Provider: {provider}")
        print(f"Models: {len(full)}")
        for m in full:
            tag = chat_unsuitable_tag(m.capabilities)
            print(f"  {m.id}{tag}")
    except Exception as e:
        # The listing lands on the same error door as the fetches:
        # a malformed provider row refuses typed at the boundary.
        return cli_handle_error_debug(e, opts.debug)
    return EXIT_OK
