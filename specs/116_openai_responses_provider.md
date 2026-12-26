# 116 — The OpenAI Responses provider (`openai-responses`)

## The law

The OpenAI Responses API is a SEPARATE PROVIDER, key spelled the long
way: `openai-responses` ("obvious and no ambiguity"). Provider = wire
adapter is the house pattern: the vllm provider exists for exactly
this reason. The Responses wire implements the same four-override
shape (complete / acomplete over the shared orchestration templates;
the stream twins drive the wire's semantic-event pump through the
shared stream template -- the inherited chat-wire stream is never
driven under this provider key). The chat wire of providers/openai stays
a separate `providers.openai_responses` module, sharing the
openai module's credential face, transport, `_headers`,
`_http_error`, model listing, and the wire-neutral atoms BY
IMPORT, never by copy.

## The wire choice is the model string

No per-model logic anywhere. The provider key IS the wire selector:
`openai-responses/<model>`. A model that does not serve the wire
fails typed from the wire at call time.

## The data seam: one catalog, two keys

The Responses wire reads the OPENAI bundled catalog. The alias is the
`_DATA_KEY_ALIASES` row in `model_info.get_lookup` (the ONE
construction point), so both keys share the one parsed instance.
The bundle is never copied and no data-file symlink is created: the
`_data_path` validator refuses file symlinks and cross-data-name keys
BY DESIGN (fail-closed), and that law stays untouched.

## The public contract

- `complete()`/`acomplete()` return `ResponsesResult`, a dataclass
  SUBCLASS of `ChatResponse`: existing consumer typing holds; the
  wire-specific faces (`response_id`, store echo,
  `incomplete_details`, the raw `output_items`) ride the subclass.
- Messages ride the canonical law, translated by the wire's own
  walker in `convert_responses`: role text items (string content),
  user images as `input_image` parts (the chat walker's data/url
  face), assistant tool-use turns split into prose + `function_call`
  items, `Role.TOOL` messages become `function_call_output` items
  linked by `call_id`.
- Tools ride the FLAT function shape (`{"type": "function", "name",
  "description", "parameters"}`); a named `tool_choice` rides the
  FLAT dict (the chat wire's nested envelope does not ride). A
  `ToolChoice` carrying `disable_parallel_tool_use=True`
  translates to `parallel_tool_calls: False` on the wire; a
  `parallel_tool_calls` OPTION passed beside it refuses typed
  (`LLMKitRequestError`) -- one face per wire knob.
- Options ride a per-wire allowlist (fail-closed: unknown keys refuse
  typed): beside the chat token faces it admits temperature, top_p
  (both with the shared numeric gate), instructions, text,
  parallel_tool_calls, truncation, prompt_cache_key, user,
  service_tier, safety_identifier, metadata, verbosity. The chat token faces (`max_tokens`,
  `max_completion_tokens`) map onto `max_output_tokens`; both at
  `max_output_tokens`; both at once refuses. A caller ask below
  the route's declared minimum output (the bundled route-keyed
  `minimum_output_cap` row) lifts UP to the floor -- clamp-up-only,
  never down; a route with no declared row never clamps; the lift
  warns naming the floor. State faces (`previous_response_id`,
  `store`, the encrypted-reasoning replay through the `include`
  allowlist) pass through verbatim.
- `stop` and `seed` REFUSE typed (`LLMKitRequestError`): the
  Responses wire carries neither (verified against the official SDK's
  create() signature); the refusal names the chat-wire route.
- The normalized reasoning level resolves through the shared ladder
  and rides the envelope `{"reasoning": {"effort": ...}}` (the chat
  wire's top-level `reasoning_effort` knob does not ride; the dict
  layer's native passthrough applies). Reasoning summary text
  extracts from `reasoning` items; `reasoning_text=True` holds on
  this wire (the chat wire's False is a chat-wire truth, never this
  provider's).
- Structured output rides `text.format` (`ResponseSchema` -> the flat
  json_schema shape; a plain dict -> the non-strict `json_object`
  form, the schema body warned unenforced at the builder -- the chat
  wire's honest face, one warn both openai wires share). The output-cap
  law is the chat wire's: a caller's own max replaces the library's
  resolved cap; the cap rides only when the caller passed none.
- The terminal faces: `incomplete` keeps the produced output and
  rides finish_reason `length` (+ `incomplete_details`); `failed`
  raises the provider's error detail typed; tool-call output rides
  finish_reason `tool_calls` (the shared vocabulary; the
  finish_reason table is aliased to openai's at construction, the
  vllm precedent). A mid-stream `error` event raises a typed
  `LLMKitProviderError` from the pump -- exactly like a failed
  status, so a mid-stream provider error never reads as a network
  cut-off.

## Shared-layer additive rows (one face each, no behavior change)

- The `llmkit.providers` registry entry (the two-lines law).
- `llmkit.finish_reason`: the vocabulary alias (the vllm precedent).
- `llmkit.orchestration` `_reasoning_tokens`: the wire's usage carries the
  reasoning count under `output_tokens_details` (the chat wire's
  `completion_tokens_details` is the chat spelling).
- `llmkit.model_info.get_lookup`: the data alias (see above).


## Verification doctrine

Each wire field carries a translator pin; malformed envelopes
refuse typed; the chat wire's translated surface stays unchanged.