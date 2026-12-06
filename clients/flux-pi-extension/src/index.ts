// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Native `pi` (`pi-coding-agent`) and `ohmypi` (`omp`) provider extension for Flux Engine.
 *
 * Features:
 * - Auto-discovers resident models from `FLUX_BASE_URL` (default `http://127.0.0.1:8899`,
 *   automatic fallback probe to `http://127.0.0.1:8888`) via `/v1/models` + `/health` + `/metrics`
 *   (and `/flux/modes` when exposed), surfacing live KV pool capacity, active mode, and tok/s.
 * - Supports `FLUX_API_KEY`, `FLUX_THINKING` (`chat_template_kwargs.enable_thinking`),
 *   `maxTokens: 65536`, and both OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`)
 *   wire protocols.
 * - Exports a typed `decide()` client for Flux's zero-decode `/v1/decisions` & `/v1/systemone`
 *   calibrated rubric endpoint.
 */

export const FLUX_PROVIDER_ID = "flux";
export const DEFAULT_FLUX_BASE_URL = "http://127.0.0.1:8899";
export const FALLBACK_FLUX_PORT = 8888;
export const FALLBACK_FLUX_BASE_URL = `http://127.0.0.1:${FALLBACK_FLUX_PORT}`;
export const DEFAULT_MAX_TOKENS = 65536;
export const DEFAULT_CONTEXT_WINDOW = 262144;
export const DEFAULT_PROBE_TIMEOUT_MS = 2500;

export type FluxWireMode = "openai" | "anthropic";
export type PiWireApi = "openai-completions" | "anthropic-messages";

export interface FluxTelemetrySummary {
  healthStatus: string;
  activeMode: string;
  kvPoolTokens: number | null;
  kvBlockSize: number | null;
  kvTotalBlocks: number | null;
  kvUsageFraction: number | null;
  tokensPerSecond: number | null;
  runningRequests: number | null;
  waitingRequests: number | null;
}

export interface ProviderModelCost {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
}

export interface ProviderModelCompat {
  supportsDeveloperRole?: boolean;
  supportsReasoningEffort?: boolean;
  maxTokensField?: "max_tokens" | "max_completion_tokens";
  chatTemplateKwargs?: {
    enable_thinking?: boolean;
  };
  extraBody?: Record<string, unknown>;
}

export interface ProviderModelConfig {
  id: string;
  name: string;
  api?: PiWireApi;
  contextWindow: number;
  maxTokens: number;
  reasoning: boolean;
  input?: Array<"text" | "image">;
  cost?: ProviderModelCost;
  headers?: Record<string, string>;
  compat?: ProviderModelCompat;
  details?: FluxTelemetrySummary;
  description?: string;
}

export interface RefreshModelsContext {
  apiKey?: string;
  signal?: AbortSignal;
}

export interface ProviderConfig {
  name?: string;
  baseUrl: string;
  api?: PiWireApi;
  apiKey?: string;
  headers?: Record<string, string>;
  compat?: ProviderModelCompat;
  models: ProviderModelConfig[];
  refreshModels?: (context?: RefreshModelsContext) => Promise<ProviderModelConfig[]>;
}

export interface ExtensionAPI {
  registerProvider(name: string, config: ProviderConfig): void;
  on?(event: string, handler: (...args: unknown[]) => unknown): void;
}

export interface FluxExtensionOptions {
  baseUrl?: string;
  apiKey?: string;
  thinking?: boolean | string;
  wireMode?: FluxWireMode;
  activeModeHint?: string;
  maxTokens?: number;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

interface MetricsRateSample {
  timestampMs: number;
  decodedTokens: number;
}

const lastRateSamples = new Map<string, MetricsRateSample>();

/**
 * Strip trailing slashes and `/v1` suffix so endpoint paths (`/health`, `/metrics`,
 * `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`) join cleanly.
 */
export function normalizeFluxOrigin(rawUrl: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/, "");
  if (trimmed.endsWith("/v1")) {
    return trimmed.slice(0, -3);
  }
  return trimmed;
}

/**
 * Parse `FLUX_THINKING` (`"1"`, `"true"`, `"on"`, `"yes"` vs `"0"`, `"false"`, `"off"`, `"no"`).
 * Returns `undefined` when unset so the server's `MODEL.toml` / runtime settings apply.
 */
export function resolveThinkingPreference(
  rawValue?: boolean | string | null,
): boolean | undefined {
  if (typeof rawValue === "boolean") {
    return rawValue;
  }
  if (typeof rawValue !== "string") {
    return undefined;
  }
  const normalized = rawValue.trim().toLowerCase();
  if (normalized === "") {
    return undefined;
  }
  if (["1", "true", "on", "yes", "enable", "enabled"].includes(normalized)) {
    return true;
  }
  if (["0", "false", "off", "no", "disable", "disabled", "none"].includes(normalized)) {
    return false;
  }
  return undefined;
}

/**
 * Construct Flux's `chat_template_kwargs` payload from an optional thinking toggle.
 */
export function buildChatTemplateKwargs(
  thinking?: boolean,
): { enable_thinking: boolean } | undefined {
  if (typeof thinking !== "boolean") {
    return undefined;
  }
  return { enable_thinking: thinking };
}

/**
 * Resolve Wire API mode (`"openai"` -> `/v1/chat/completions`, `"anthropic"` -> `/v1/messages`).
 */
export function resolveWireMode(rawMode?: string | null): FluxWireMode {
  const normalized = (rawMode ?? "").trim().toLowerCase();
  if (normalized === "anthropic" || normalized === "messages" || normalized === "anthropic-messages") {
    return "anthropic";
  }
  return "openai";
}

/**
 * Build auth and Flux template headers for outbound requests.
 */
export function buildFluxHeaders(apiKey?: string): Record<string, string> {
  const headers: Record<string, string> = {};
  const trimmed = apiKey?.trim();
  if (trimmed) {
    headers.Authorization = `Bearer ${trimmed}`;
    headers["x-api-key"] = trimmed;
  }
  return headers;
}

export interface ParsedPrometheusMetrics {
  kvPoolTokens: number | null;
  kvBlockSize: number | null;
  kvTotalBlocks: number | null;
  kvUsageFraction: number | null;
  decodeStepMs: number | null;
  decodedTokensTotal: number | null;
  runningRequests: number | null;
  waitingRequests: number | null;
}

/**
 * Parse Flux's `/metrics` OpenMetrics text (`vllm:*` header + `atlas_*` gauges/counters).
 */
export function parseFluxMetrics(metricsText: string): ParsedPrometheusMetrics {
  let kvPoolTokens: number | null = null;
  let kvBlockSize: number | null = null;
  let kvTotalBlocks: number | null = null;
  let kvUsageFraction: number | null = null;
  let decodeStepMs: number | null = null;
  let decodedTokensTotal: number | null = null;
  let generationTokensTotal: number | null = null;
  let runningRequests: number | null = null;
  let waitingRequests: number | null = null;

  for (const rawLine of metricsText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) {
      continue;
    }

    if (line.startsWith("vllm:cache_config_info{")) {
      const kvMatch = /kv_cache_size_tokens="(\d+)"/.exec(line);
      const bsMatch = /block_size="(\d+)"/.exec(line);
      const nbMatch = /num_gpu_blocks="(\d+)"/.exec(line);
      if (kvMatch) {
        kvPoolTokens = Number.parseInt(kvMatch[1], 10);
      }
      if (bsMatch) {
        kvBlockSize = Number.parseInt(bsMatch[1], 10);
      }
      if (nbMatch) {
        kvTotalBlocks = Number.parseInt(nbMatch[1], 10);
      }
      continue;
    }

    const parts = line.split(/\s+/);
    if (parts.length < 2) {
      continue;
    }
    const metricName = parts[0];
    const numericVal = Number.parseFloat(parts[parts.length - 1]);
    if (!Number.isFinite(numericVal)) {
      continue;
    }

    switch (metricName) {
      case "vllm:kv_cache_usage_perc":
        kvUsageFraction = numericVal;
        break;
      case "vllm:num_requests_running":
      case "atlas_requests_active":
        runningRequests = numericVal;
        break;
      case "vllm:num_requests_waiting":
        waitingRequests = numericVal;
        break;
      case "atlas_decode_step_ms":
        decodeStepMs = numericVal;
        break;
      case "atlas_decoded_tokens_total":
        decodedTokensTotal = numericVal;
        break;
      case "vllm:generation_tokens_total":
      case "atlas_generation_tokens_total":
        generationTokensTotal = numericVal;
        break;
      default:
        break;
    }
  }

  return {
    kvPoolTokens,
    kvBlockSize,
    kvTotalBlocks,
    kvUsageFraction,
    decodeStepMs,
    decodedTokensTotal: decodedTokensTotal ?? generationTokensTotal,
    runningRequests,
    waitingRequests,
  };
}

/**
 * Format compact human-readable model telemetry badge for `pi` / `omp` model pickers.
 */
export function formatModelDetailsLabel(
  modelId: string,
  telemetry: FluxTelemetrySummary,
): string {
  const segments: string[] = [`mode=${telemetry.activeMode}`];
  if (telemetry.kvPoolTokens !== null && telemetry.kvPoolTokens > 0) {
    const kvK = Math.round(telemetry.kvPoolTokens / 1024);
    const usageSuffix =
      telemetry.kvUsageFraction !== null
        ? ` (${Math.round(telemetry.kvUsageFraction * 100)}% used)`
        : "";
    segments.push(`KV ${kvK}K tok${usageSuffix}`);
  }
  if (telemetry.tokensPerSecond !== null && telemetry.tokensPerSecond > 0) {
    segments.push(`${telemetry.tokensPerSecond.toFixed(1)} tok/s`);
  }
  return `${modelId} [${segments.join(" | ")}]`;
}

async function fetchWithTimeout(
  fetchImpl: typeof fetch,
  url: string,
  init: RequestInit,
  timeoutMs: number,
  externalSignal?: AbortSignal,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const onAbort = () => controller.abort();
  externalSignal?.addEventListener("abort", onAbort, { once: true });
  try {
    return await fetchImpl(url, {
      ...init,
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener("abort", onAbort);
  }
}

export interface DiscoveredFluxEndpoint {
  origin: string;
  reachable: boolean;
  healthStatus: string;
  readyModel: string | null;
}

/**
 * Probe candidate Flux origins (`FLUX_BASE_URL`, or `http://127.0.0.1:8899` then `:8888`).
 */
export async function discoverFluxServer(
  options: FluxExtensionOptions = {},
  signal?: AbortSignal,
): Promise<DiscoveredFluxEndpoint> {
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? DEFAULT_PROBE_TIMEOUT_MS;
  const configuredUrl = options.baseUrl ?? process.env.FLUX_BASE_URL;
  const candidates = configuredUrl?.trim()
    ? [normalizeFluxOrigin(configuredUrl)]
    : [DEFAULT_FLUX_BASE_URL, FALLBACK_FLUX_BASE_URL];

  const headers = buildFluxHeaders(options.apiKey ?? process.env.FLUX_API_KEY);

  for (const origin of candidates) {
    try {
      const resp = await fetchWithTimeout(
        fetchImpl,
        `${origin}/health`,
        { method: "GET", headers },
        timeoutMs,
        signal,
      );
      if (resp.ok || resp.status === 503) {
        const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
        return {
          origin,
          reachable: true,
          healthStatus: typeof body.status === "string" ? body.status : resp.ok ? "ready" : "loading",
          readyModel: typeof body.model === "string" ? body.model : null,
        };
      }
    } catch {
      // Probe next candidate port.
    }
  }

  return {
    origin: candidates[0] ?? DEFAULT_FLUX_BASE_URL,
    reachable: false,
    healthStatus: "unreachable",
    readyModel: null,
  };
}

interface OpenAIModelsPayload {
  data?: Array<{
    id: string;
    max_model_len?: number;
  }>;
}

interface FluxModesPayload {
  active_mode?: string;
  scheduler?: {
    delivered_tps?: number;
    kv_blocks_free?: number;
    kv_blocks_total?: number;
  } | null;
}

function estimateTokensPerSecond(
  origin: string,
  parsed: ParsedPrometheusMetrics,
  modesPayload: FluxModesPayload | null,
  nowMs: number,
): number | null {
  if (
    modesPayload?.scheduler &&
    typeof modesPayload.scheduler.delivered_tps === "number" &&
    modesPayload.scheduler.delivered_tps > 0
  ) {
    return modesPayload.scheduler.delivered_tps;
  }

  if (parsed.decodedTokensTotal !== null) {
    const prev = lastRateSamples.get(origin);
    lastRateSamples.set(origin, {
      timestampMs: nowMs,
      decodedTokens: parsed.decodedTokensTotal,
    });
    if (prev && nowMs > prev.timestampMs && parsed.decodedTokensTotal > prev.decodedTokens) {
      const elapsedSec = (nowMs - prev.timestampMs) / 1000;
      if (elapsedSec > 0.05) {
        return (parsed.decodedTokensTotal - prev.decodedTokens) / elapsedSec;
      }
    }
  }

  if (parsed.decodeStepMs !== null && parsed.decodeStepMs > 0) {
    return 1000 / parsed.decodeStepMs;
  }

  return null;
}

/**
 * Discover models from `/v1/models` enriched with live `/health`, `/metrics`, and `/flux/modes`.
 */
export async function discoverFluxModels(
  options: FluxExtensionOptions = {},
  signal?: AbortSignal,
): Promise<{ origin: string; models: ProviderModelConfig[]; telemetry: FluxTelemetrySummary }> {
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? DEFAULT_PROBE_TIMEOUT_MS;
  const apiKey = options.apiKey ?? process.env.FLUX_API_KEY;
  const headers = buildFluxHeaders(apiKey);
  const wireMode = options.wireMode ?? resolveWireMode(process.env.FLUX_WIRE_MODE);
  const wireApi: PiWireApi =
    wireMode === "anthropic" ? "anthropic-messages" : "openai-completions";
  const maxTokens = options.maxTokens ?? DEFAULT_MAX_TOKENS;
  const thinkingPref = resolveThinkingPreference(
    options.thinking ?? process.env.FLUX_THINKING,
  );
  const chatTemplateKwargs = buildChatTemplateKwargs(thinkingPref);

  const endpoint = await discoverFluxServer(options, signal);
  const origin = endpoint.origin;

  let rawModels: Array<{ id: string; max_model_len?: number }> = [];
  let metricsParsed: ParsedPrometheusMetrics = {
    kvPoolTokens: null,
    kvBlockSize: null,
    kvTotalBlocks: null,
    kvUsageFraction: null,
    decodeStepMs: null,
    decodedTokensTotal: null,
    runningRequests: null,
    waitingRequests: null,
  };
  let modesPayload: FluxModesPayload | null = null;

  if (endpoint.reachable) {
    const [modelsRes, metricsRes, modesRes] = await Promise.allSettled([
      fetchWithTimeout(fetchImpl, `${origin}/v1/models`, { method: "GET", headers }, timeoutMs, signal),
      fetchWithTimeout(fetchImpl, `${origin}/metrics`, { method: "GET", headers }, timeoutMs, signal),
      fetchWithTimeout(fetchImpl, `${origin}/flux/modes`, { method: "GET", headers }, timeoutMs, signal),
    ]);

    if (modelsRes.status === "fulfilled" && modelsRes.value.ok) {
      const payload = (await modelsRes.value.json().catch(() => ({}))) as OpenAIModelsPayload;
      if (Array.isArray(payload.data)) {
        rawModels = payload.data.filter((m) => typeof m?.id === "string" && m.id.length > 0);
      }
    }
    if (metricsRes.status === "fulfilled" && metricsRes.value.ok) {
      const text = await metricsRes.value.text().catch(() => "");
      metricsParsed = parseFluxMetrics(text);
    }
    if (modesRes.status === "fulfilled" && modesRes.value.ok) {
      modesPayload = (await modesRes.value.json().catch(() => null)) as FluxModesPayload | null;
    }
  }

  if (rawModels.length === 0 && endpoint.readyModel) {
    rawModels = [{ id: endpoint.readyModel, max_model_len: DEFAULT_CONTEXT_WINDOW }];
  }
  if (rawModels.length === 0) {
    const fallbackId = process.env.FLUX_MODEL_ID?.trim() || "flux-local";
    rawModels = [{ id: fallbackId, max_model_len: DEFAULT_CONTEXT_WINDOW }];
  }

  const activeMode =
    modesPayload?.active_mode ||
    options.activeModeHint ||
    process.env.FLUX_MODE?.trim() ||
    "auto";

  const tokensPerSecond = estimateTokensPerSecond(
    origin,
    metricsParsed,
    modesPayload,
    Date.now(),
  );

  const telemetry: FluxTelemetrySummary = {
    healthStatus: endpoint.healthStatus,
    activeMode,
    kvPoolTokens: metricsParsed.kvPoolTokens,
    kvBlockSize: metricsParsed.kvBlockSize,
    kvTotalBlocks: metricsParsed.kvTotalBlocks,
    kvUsageFraction: metricsParsed.kvUsageFraction,
    tokensPerSecond,
    runningRequests: metricsParsed.runningRequests,
    waitingRequests: metricsParsed.waitingRequests,
  };

  const modelCompat: ProviderModelCompat = {
    supportsDeveloperRole: true,
    supportsReasoningEffort: true,
    maxTokensField: "max_tokens",
    ...(chatTemplateKwargs
      ? {
          chatTemplateKwargs,
          extraBody: { chat_template_kwargs: chatTemplateKwargs },
        }
      : {}),
  };

  const models: ProviderModelConfig[] = rawModels.map((entry) => {
    const contextWindow =
      typeof entry.max_model_len === "number" && entry.max_model_len > 0
        ? entry.max_model_len
        : DEFAULT_CONTEXT_WINDOW;
    const effectiveMaxTokens = Math.min(maxTokens, contextWindow);
    const label = formatModelDetailsLabel(entry.id, telemetry);
    return {
      id: entry.id,
      name: label,
      api: wireApi,
      contextWindow,
      maxTokens: effectiveMaxTokens,
      reasoning: thinkingPref ?? true,
      input: ["text", "image"],
      cost: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
      },
      ...(Object.keys(headers).length > 0 ? { headers } : {}),
      compat: modelCompat,
      details: telemetry,
      description: label,
    };
  });

  return { origin, models, telemetry };
}

/**
 * Build the complete `ProviderConfig` for Flux in either OpenAI (`/v1/chat/completions`)
 * or Anthropic (`/v1/messages`) wire mode.
 */
export async function buildFluxProviderConfig(
  options: FluxExtensionOptions = {},
): Promise<ProviderConfig> {
  const wireMode = options.wireMode ?? resolveWireMode(process.env.FLUX_WIRE_MODE);
  const wireApi: PiWireApi =
    wireMode === "anthropic" ? "anthropic-messages" : "openai-completions";
  const apiKey = options.apiKey ?? process.env.FLUX_API_KEY;
  const headers = buildFluxHeaders(apiKey);
  const thinkingPref = resolveThinkingPreference(
    options.thinking ?? process.env.FLUX_THINKING,
  );
  const chatTemplateKwargs = buildChatTemplateKwargs(thinkingPref);

  const initial = await discoverFluxModels({ ...options, wireMode });
  // OpenAI wire mode expects `${origin}/v1` (yielding `/v1/chat/completions`),
  // while Anthropic wire mode expects `${origin}` (yielding `/v1/messages`).
  const providerBaseUrl = wireMode === "anthropic" ? initial.origin : `${initial.origin}/v1`;

  return {
    name: "Flux Engine (GB10 Local)",
    baseUrl: providerBaseUrl,
    api: wireApi,
    ...(apiKey?.trim() ? { apiKey: apiKey.trim() } : {}),
    ...(Object.keys(headers).length > 0 ? { headers } : {}),
    compat: {
      supportsDeveloperRole: true,
      supportsReasoningEffort: true,
      maxTokensField: "max_tokens",
      ...(chatTemplateKwargs
        ? {
            chatTemplateKwargs,
            extraBody: { chat_template_kwargs: chatTemplateKwargs },
          }
        : {}),
    },
    models: initial.models,
    async refreshModels(ctx?: RefreshModelsContext): Promise<ProviderModelConfig[]> {
      const refreshed = await discoverFluxModels(
        {
          ...options,
          wireMode,
          apiKey: ctx?.apiKey ?? apiKey,
        },
        ctx?.signal,
      );
      return refreshed.models;
    },
  };
}

// ── Zero-Decode `/v1/decisions` & `/v1/systemone` Client ────────────────────

export interface ChoiceQuestionSpec {
  type: "choice";
  instructions?: string;
  criteria: Record<string, string | null>;
}

export interface NoulQuestionSpec {
  type: "noul";
  instructions?: string;
  criteria?: {
    false?: string | null;
    true?: string | null;
  } | null;
}

export interface ScoreQuestionSpec {
  type: "score";
  instructions?: string;
  criteria: string[];
}

export type DecisionQuestionSpec =
  | ChoiceQuestionSpec
  | NoulQuestionSpec
  | ScoreQuestionSpec;

export interface DecisionRequest<
  Q extends Record<string, DecisionQuestionSpec> = Record<string, DecisionQuestionSpec>,
> {
  model?: string;
  state: string;
  questions: Q;
}

export interface ChoiceDecisionAnswer {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface NoulDecisionAnswer {
  type: "noul";
  noul: number;
}

export interface ScoreDecisionAnswer {
  type: "score";
  score: number;
  probabilities: Record<string, number>;
  confidence: number;
  legend: Record<string, string>;
}

export type DecisionAnswer =
  | ChoiceDecisionAnswer
  | NoulDecisionAnswer
  | ScoreDecisionAnswer;

export type InferDecisionAnswers<Q extends Record<string, DecisionQuestionSpec>> = {
  [K in keyof Q]: Q[K] extends ChoiceQuestionSpec
    ? ChoiceDecisionAnswer
    : Q[K] extends NoulQuestionSpec
      ? NoulDecisionAnswer
      : Q[K] extends ScoreQuestionSpec
        ? ScoreDecisionAnswer
        : DecisionAnswer;
};

export interface DecisionUsage {
  input_tokens: number;
  output_tokens: number;
}

export interface DecisionResponse<
  Q extends Record<string, DecisionQuestionSpec> = Record<string, DecisionQuestionSpec>,
> {
  object: string;
  model: string;
  answers: InferDecisionAnswers<Q>;
  decisions: InferDecisionAnswers<Q>;
  usage: DecisionUsage;
}

export interface FluxDecideOptions {
  baseUrl?: string;
  apiKey?: string;
  endpointPath?: "/v1/decisions" | "/v1/systemone" | "/decisions" | "/systemone";
  timeoutMs?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

export class FluxDecisionError extends Error {
  readonly status: number;
  readonly param: string | null;
  readonly code: string | null;

  constructor(
    message: string,
    status: number,
    param: string | null = null,
    code: string | null = null,
  ) {
    super(message);
    this.name = "FluxDecisionError";
    this.status = status;
    this.param = param;
    this.code = code;
  }
}

/**
 * Evaluate calibrated zero-decode rubric questions via Flux's `POST /v1/decisions` API.
 */
export async function decide<Q extends Record<string, DecisionQuestionSpec>>(
  request: DecisionRequest<Q>,
  options: FluxDecideOptions = {},
): Promise<DecisionResponse<Q>> {
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? 15000;
  const endpointPath = options.endpointPath ?? "/v1/decisions";
  const configuredUrl = options.baseUrl ?? process.env.FLUX_BASE_URL;
  const origin = configuredUrl?.trim()
    ? normalizeFluxOrigin(configuredUrl)
    : (
        await discoverFluxServer(
          { apiKey: options.apiKey, timeoutMs: DEFAULT_PROBE_TIMEOUT_MS, fetchImpl },
          options.signal,
        )
      ).origin;

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...buildFluxHeaders(options.apiKey ?? process.env.FLUX_API_KEY),
  };

  const resp = await fetchWithTimeout(
    fetchImpl,
    `${origin}${endpointPath}`,
    {
      method: "POST",
      headers,
      body: JSON.stringify(request),
    },
    timeoutMs,
    options.signal,
  );

  const payload = (await resp.json().catch(() => null)) as Record<string, unknown> | null;
  if (!resp.ok) {
    const errObj =
      payload && typeof payload.error === "object" && payload.error !== null
        ? (payload.error as Record<string, unknown>)
        : null;
    const message =
      (typeof errObj?.message === "string" && errObj.message) ||
      `Flux decision request failed with HTTP ${resp.status}`;
    const param = typeof errObj?.param === "string" ? errObj.param : null;
    const code = typeof errObj?.code === "string" ? errObj.code : null;
    throw new FluxDecisionError(message, resp.status, param, code);
  }

  return payload as unknown as DecisionResponse<Q>;
}

/**
 * Register the `"flux"` provider on a `pi` / `ohmypi` `ExtensionAPI` host.
 */
export async function registerFluxProvider(
  pi: ExtensionAPI,
  options: FluxExtensionOptions = {},
): Promise<ProviderConfig> {
  const config = await buildFluxProviderConfig(options);
  pi.registerProvider(FLUX_PROVIDER_ID, config);
  return config;
}

/**
 * Default `pi` / `ohmypi` (`omp`) extension entrypoint.
 */
export default async function fluxPiExtension(
  pi: ExtensionAPI,
  options?: FluxExtensionOptions,
): Promise<void> {
  await registerFluxProvider(pi, options);
}
