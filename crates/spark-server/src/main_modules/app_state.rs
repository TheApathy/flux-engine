// SPDX-License-Identifier: AGPL-3.0-only

//! Shared application state passed to all HTTP handlers.

use std::sync::Arc;

use tokio::sync::mpsc;

use crate::api::InferenceRequest;
use crate::tokenizer::ChatTokenizer;
use crate::{
    auth, conversation_store, rate_limiter, reasoning_parser, request_dumper, response_store,
    tool_parser,
};

/// Shared application state accessible from all HTTP handlers.
pub struct AppState {
    pub tokenizer: ChatTokenizer,
    pub model_name: String,
    pub max_seq_len: usize,
    /// Effective scheduler concurrency, used for image ownership admission.
    pub max_batch_size: usize,
    /// `/flux/modes` `serving` block, built at load from RESOLVED scheduler facts
    /// (effective batch width after EP, installed proposer, resolved draft count),
    /// never recomputed from the original serve args.
    pub serving: serde_json::Value,
    /// True when static YaRN scaling is active. Until persistent multimodal
    /// position deltas are implemented, request admission uses this to keep
    /// the extended context text-only.
    pub yarn_context: bool,
    pub request_tx: mpsc::Sender<InferenceRequest>,
    /// Vision config for VL models — None for text-only models.
    pub vision_config: Option<atlas_core::config::VisionConfig>,
    /// The served model is DeepSeek-V4.1 (`model_type = "deepseek_v41"`):
    /// chat prompts are rendered and outputs parsed by `crate::dsv41` (the
    /// production Python server's semantics), see `api/dsv41.rs`.
    pub dsv41: bool,
    /// The served model is Muse Glimmer 1.5 (`model_type = "muse_glimmer"`):
    /// outputs are decoded with special tokens preserved and routed across
    /// `to=self` / `to=commentary` / `to=<tool>` / `to=user` channels with ATEM
    /// tool-call parsing via `crate::muse_glimmer`.
    pub muse_glimmer: bool,
    /// deepseek_v41 image input: config.json's `vision_config` preprocessing
    /// parameters for `crate::dsv41::vision`. None = text-only.
    pub dsv41_vision: Option<crate::dsv41::vision::VisionConfig>,
    /// Default sampling temperature from generation_config.json.
    pub default_temperature: f32,
    /// Default top-k from generation_config.json.
    pub default_top_k: u32,
    /// Default top-p from generation_config.json.
    pub default_top_p: f32,
    /// Default top-n-sigma from generation_config.json or CLI.
    pub default_top_n_sigma: f32,
    /// Default min-p from generation_config.json or CLI.
    pub default_min_p: f32,
    /// Tool call parser. None = tool calling disabled.
    /// F69 (2026-04-29): Arc instead of Box so the same instance can
    /// be cloned into per-request `GrammarSpec::ToolCall { parser, … }`
    /// for symmetric grammar dispatch via the trait.
    pub tool_call_parser: Option<std::sync::Arc<dyn tool_parser::ToolCallParser>>,
    /// Reasoning parser for thinking block detection. None = no thinking support.
    pub reasoning_parser: Option<Box<dyn reasoning_parser::ReasoningParser>>,
    /// Token ID for end-of-thinking — used to split thinking from content in blocking path.
    /// Derived from reasoning_parser.end_token_id() at startup.
    pub think_end_token_id: Option<u32>,
    /// Token ID for `<think>` — used to detect template-injected
    /// thinking-mode start so we can flip `enable_thinking=true` even
    /// when the request didn't ask for it. MiniMax M2's chat template
    /// always appends `<think>\n` at `add_generation_prompt`, so the
    /// model is implicitly inside thinking from token 1; without this
    /// detection Atlas would never enforce `max_thinking_budget` and
    /// the model can ramble for the full `max_tokens`.
    pub think_start_token_id: Option<u32>,
    /// Max output tokens for tool-calling requests (CLI --tool-max-tokens).
    pub tool_max_tokens: usize,
    /// Model-specific sampling presets from MODEL.toml (per-category defaults).
    pub sampling_presets: atlas_kernels::SamplingPresets,
    /// Token ID for `<tool_call>` — used for logit bias boost when tools are active.
    pub tool_call_start_token_id: Option<u32>,
    /// Auto-compact threshold (fraction of max_seq_len). None = disabled.
    pub auto_compact_threshold: Option<f32>,
    /// Readiness flag: true after model is loaded and scheduler is running.
    pub model_ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Default request timeout in seconds. 0 = no timeout.
    pub request_timeout: u32,
    /// Effective context length for agentic tasks (from MODEL.toml).
    /// Compaction triggers when prompt exceeds 50% of this value.
    /// 0 = use max_seq_len instead.
    ///
    /// Wired in at the `serve_load.rs` construction site (`effective_context: 0`)
    /// and reserved for future compaction trigger plumbing.
    #[allow(dead_code)]
    pub effective_context: usize,
    /// Model-specific behavior overrides from MODEL.toml `[behavior]`.
    /// Embedded at build time via atlas-kernels.
    pub behavior: atlas_kernels::ModelBehavior,
    /// Global kill switch for thinking / reasoning output. When true,
    /// thinking is forced OFF regardless of the request body or the
    /// model's MODEL.toml default. Wired from `--disable-thinking`.
    pub disable_thinking: bool,
    /// Per-process kill switch for the API streaming SimHash semantic-loop
    /// guard. Scheduler watchdog controls remain independent.
    pub disable_simhash_watchdog: bool,
    /// Server-level default chat template kwargs applied when the client
    /// sends no thinking parameters. Overridden per-request by the request
    /// body. Wired from `--default-chat-template-kwargs`.
    pub default_chat_template_kwargs: Option<crate::openai::ChatTemplateKwargs>,
    /// Output allowance for requests that omit their max-tokens field.
    /// `None` keeps the 4096-token wire default. Wired from
    /// `--default-max-tokens`.
    pub default_max_tokens: Option<usize>,
    /// Live-adjustable request defaults (`/v1/flux/settings`). Request
    /// handlers resolve thinking, sampling and `max_tokens` defaults from one
    /// `runtime.snapshot()` taken at admission, not from the startup fields.
    pub runtime: crate::runtime_settings::RuntimeSettings,
    /// Shared in-memory store for stateful Responses API resume
    /// (`previous_response_id`) and opt-in Chat-Completions storage
    /// (`store: true`). Bounded LRU + TTL; env-configured at startup.
    pub response_store: Arc<response_store::ResponseStore>,
    /// Per-identity rate limiter. Pure passthrough when both
    /// ATLAS_RATE_LIMIT_RPM and ATLAS_RATE_LIMIT_TPM are 0 (default).
    pub rate_limiter: Arc<rate_limiter::RateLimiter>,
    /// Conversations API store (items indexed by conv_id).
    pub conversation_store: Arc<conversation_store::ConversationStore>,
    /// Request/response dumper for `--dump`. None = disabled (zero
    /// overhead; handler call sites short-circuit on Option::None).
    pub dump_writer: Option<request_dumper::DumpHandle>,
    /// API-key auth configuration. `Some` ⇒ auth is active (configured via
    /// `--require-auth`, `--auth-token`, `--auth-tokens-file`, or `FLUX_API_KEY`)
    /// and the middleware enforces `Authorization: Bearer <token>` or
    /// `x-api-key: <token>` against the loaded set. `None` ⇒ auth is disabled.
    pub auth: Option<Arc<auth::AuthConfig>>,
}
