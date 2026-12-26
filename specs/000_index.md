# llmkit Specifications -- Index

This directory holds the specification for the `llmkit` library and
its CLI. Specs describe what the package is and how to use it; they
are not a historical record.

The numbering scheme leaves gaps of 10 between topics so that new
specs can slot in without renumbering. The 0xx range is the library
surface, the 2xx range is the CLI surface.

## Library

- [010 -- Purpose, Goals, Non-Goals](010_purpose_goals_non_goals.md)
- [020 -- Public Surface](020_public_surface.md) -- `LLMClient`, messages,
  `ChatResponse`, errors, streaming, tool calling
- [030 -- Routing Rules](030_routing.md) -- model-string parsing, default
  provider resolution
- [040 -- Providers](040_providers.md) -- per-provider details
  (Ollama, Anthropic, OpenAI, vLLM, Gemini, openai-responses, Mock, ONNX)
- [050 -- Canonical Model Metadata](050_model_metadata.md) -- `ModelInfo`,
  the bundled JSON provider file (canonical home for all bundled
  provider metadata: exact model rows, the ordered family list,
  `defaults`, `error_taxonomy`), capability vocabulary
- [060 -- Provider Registry & Seam](060_provider_registry.md) -- the
  add-a-provider contract: registry, named instances, model data
- [070 -- Configuration](070_configuration.md) -- constructor args,
  per-provider config, env-var precedence. The `format_schema` contract
  is documented here.
- [080 -- Logging and Diagnostics](080_logging.md) -- `llmkit.diagnostics`: the package logger, the `--log-level` face, the stdout/stderr contract
- [090 -- Billing Error Handling](090_billing_error_handling.md) -- `LLMKitQuotaError`,
  the billing-detection algorithm (structured-code-first,
  fail-toward-retryable) + per-provider signal data in the JSON
  `error_taxonomy` block
- [091 -- Retry Policy](091_retry_policy.md) -- retryable error classification,
  exponential backoff, logging levels, streaming boundary
- [092 -- AsyncClient](092_async_client.md) -- `AsyncLLMClient`, one provider
  class with two method sets, `ClientMixin`, async transport
- [093 -- Schema Walker Allowlist](093_schema_walker_allowlist.md) -- the shared
  schema walker (`llmkit.schema_utils.inject_additional_properties_false`,
  used by the strict structured-output paths) only recurses into JSON
  Schema structural keys
- [094 -- Kwargs Validation](094_kwarg_validation.md) -- Per-provider
  `__init__` kwarg validation
- [095 -- Streaming Read Timeout](095_streaming_read_timeout.md) --
  per-request read timeout on streaming calls (900s default), stall
  mapping to `LLMKitStreamTimeoutError`
- [096 -- Streaming Partial Text](096_streaming_partial_text.md) --
  `LLMKitStreamError` carries `partial_text` for mid-stream failures
- [097 -- Streaming Skeleton](097_streaming_skeleton.md) -- the shared
  streaming skeleton and callback protocol (hooks carried in a frozen
  `StreamHooks`), truncated-chunk lifecycle
- [099 -- Mock Provider](099_mock_provider.md) -- `MockLLMProvider` with
  `CallRecord`, 4 mock models, error simulation
- [100 -- ClientConfig](100_client_config.md) -- `ClientConfig` dataclass;
  `ClientConfig.from_env()` is the recommended env-driven entry point
- [102 -- Provider Template Methods](102_provider_template_methods.md) --
  shared non-streaming template methods on the provider base class
- [103 -- Gemini Provider](103_gemini_provider.md) -- native Gemini
  provider: message/tool/streaming translations
- [104 -- General-Purpose Provider Features](104_general_purpose_features.md)
  -- `seed`, `stop`, extended usage fields as first-class parameters
- [105 -- Structured Outputs](105_structured_outputs.md) -- strict
  schemas, client-side validation, per-provider model gates, the
  shared schema walker
- [106 -- ONNX Provider](106_onnx_provider.md) -- local provider: image
  and text embeddings, transcription, synthesis; external weights
- [107 -- Module Architecture](107_module_architecture.md) -- the module map: one home per concern, the doctrine rows, the invariants the tests pin
- [108 -- Density: Universal Token Estimation](108_density_token_estimation.md)
  -- `estimate_tokens` (bounded estimates with confidence tiers),
  `provider.exact_tokens`, per-model calibration
- [110 -- Normalized Reasoning](110_normalized_reasoning.md) -- the
  thinking capability at the client surface (`reasoning` /
  `include_reasoning`), translated per provider; degradation is never
  silent
- [111 -- Anthropic Provider](111_anthropic_provider.md) -- the
  whole-provider home: translation, tools, structured outputs,
  errors, streaming, usage, prompt caching
- [112 -- vLLM Provider](112_vllm_provider.md) -- the OpenAI-wire
  subclass: vLLM's own provider identity, serving-truth discovery,
  env pair, fail-closed throughout
- [113 -- Ollama Provider](113_ollama_provider.md)
  -- the local-native wire: NDJSON streams, the cloud gate family,
  the /api/show fan-out, exact_tokens' server probe
- [115 -- OpenAI Provider](115_openai_provider.md)
  -- the Chat-Completions wire: payload law, tool calling, the
  reasoning degrade, streaming; the family base 116 rides
- [116 -- OpenAI Responses Provider](116_openai_responses_provider.md)
  -- the Responses-wire provider
- [117 -- Media Generation](117_media_generation.md) -- MediaBlock on
  the response face, AudioBlock on the input face, the
  generate_image intent

## CLI

- [200 -- CLI Overview](200_cli_overview.md) -- install, entry point,
  subcommand list
- [210 -- Global Flags](210_cli_global_flags.md) -- flags shared by all
  subcommands
- [220 -- `llmkit chat`](220_cli_chat.md)
- [230 -- `llmkit complete`](230_cli_complete.md)
- [240 -- `llmkit embed`](240_cli_embed.md)
- [250 -- `llmkit models`](250_cli_models.md)
- [260 -- `llmkit providers`](260_cli_providers.md)
- [265 -- `llmkit estimate`](265_cli_estimate.md) -- offline universal
  token estimation
- [270 -- `llmkit version`](270_cli_version.md)
- [275 -- `llmkit transcribe`](275_cli_transcribe.md) -- local ONNX
  transcription
- [276 -- `llmkit speak`](276_cli_speak.md) -- local ONNX speech
  synthesis
- [285 -- `llmkit bench`](285_cli_bench.md) -- multi-model performance
  benchmarking (CLI-only, public API only)
- [290 -- What the CLI Does NOT Do](290_cli_non_goals.md)

## Publication

- [999 -- Publication Deltas](999_pypi_procedure.md) -- what differs
  when publishing the `openllmkit` distribution

## Cross-cutting

- [`environment.md`](../environment.md) (at the project root) -- all
  environment variables recognized by the library and the CLI, in one
  place.
