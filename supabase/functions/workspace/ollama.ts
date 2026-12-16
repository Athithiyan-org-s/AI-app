export type ResponseMode = "fast" | "standard" | "deep";

export interface OllamaConfig {
  baseUrl: string;
  username: string;
  password: string;
  isLoopback: boolean;
  configured: boolean;
  chatModel: string;
  embedModel: string;
  embedDimensions: number;
  numGpu: number;
  numCtx: number;
  numBatch: number;
  keepAlive: number;
  maxConcurrent: number;
  connectTimeoutMs: number;
  coldStartTimeoutMs: number;
  streamIdleTimeoutMs: number;
  maxExecutionMs: number;
  inferenceTimeoutMs: number;
  embedTimeoutMs: number;
}

export class OllamaError extends Error {
  code: string;
  status: number;
  retryable: boolean;
  partialContent?: string;
  partialStats?: Record<string, number>;

  constructor(
    code: string,
    status: number,
    message: string,
    retryable = false,
    partialContent?: string,
    partialStats?: Record<string, number>,
  ) {
    super(message);
    this.code = code;
    this.status = status;
    this.retryable = retryable;
    if (partialContent) this.partialContent = partialContent;
    if (partialStats) this.partialStats = partialStats;
  }
}

function intEnv(name: string, fallback: number, min: number, max: number): number {
  const raw = Deno.env.get(name);
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, parsed));
}

function isLoopbackHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  return host === "127.0.0.1" || host === "localhost" || host === "host.docker.internal" || host === "[::1]" || host === "::1";
}

export function loadOllamaConfig(): OllamaConfig {
  const rawUrl = (Deno.env.get("OLLAMA_BASE_URL") || "https://repeal-sandbag-synthesis.ngrok-free.dev").trim().replace(/\/+$/, "");
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new OllamaError("misconfigured", 500, "Invalid OLLAMA_BASE_URL configuration.", false);
  }
  const loopback = isLoopbackHost(parsed.hostname);
  if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && loopback)) {
    throw new OllamaError("misconfigured", 500, "OLLAMA_BASE_URL must use HTTPS (or loopback HTTP for local testing).", false);
  }
  if (parsed.username || parsed.password) {
    throw new OllamaError("misconfigured", 500, "Credentials must not be embedded in OLLAMA_BASE_URL.", false);
  }

  const username = (Deno.env.get("OLLAMA_BASIC_AUTH_USER") || Deno.env.get("OLLAMA_USERNAME") || "thinkframe").trim();
  const password = Deno.env.get("OLLAMA_BASIC_AUTH_PASSWORD") || Deno.env.get("OLLAMA_PASSWORD") || "";
  const requireAuth = Deno.env.get("OLLAMA_REQUIRE_AUTH") !== "false";
  const configured = loopback ? true : (!requireAuth || password.length > 0);

  const supaUrl = (Deno.env.get("SUPABASE_URL") || "").toLowerCase();
  const isLocalSupabase = /^https?:\/\/(127\.0\.0\.1|localhost|kong|host\.docker\.internal)(:|\/|$)/.test(supaUrl);
  // Supabase Edge Runtime (local CLI & Free tier) terminates isolates at 150s wall-clock.
  // Keep a safe 18s buffer (~132s) so partial answers & inference slots flush cleanly before hard termination,
  // while still honoring explicit higher EDGE_MAX_EXECUTION_MS / OLLAMA_INFERENCE_TIMEOUT_MS on Paid 400s plans.
  const defaultMaxExecution = 132000;
  const maxExecutionMs = intEnv(
    "EDGE_MAX_EXECUTION_MS",
    intEnv("OLLAMA_INFERENCE_TIMEOUT_MS", defaultMaxExecution, 20000, 385000),
    20000,
    385000,
  );
  const coldStartTimeoutMs = intEnv(
    "OLLAMA_COLD_START_TIMEOUT_MS",
    Math.min(115000, Math.max(15000, maxExecutionMs - 12000)),
    10000,
    maxExecutionMs,
  );
  const streamIdleTimeoutMs = intEnv("OLLAMA_STREAM_IDLE_TIMEOUT_MS", 45000, 10000, 120000);

  return {
    baseUrl: parsed.origin + parsed.pathname.replace(/\/+$/, ""),
    username,
    password,
    isLoopback: loopback,
    configured,
    chatModel: (Deno.env.get("OLLAMA_CHAT_MODEL") || "tfm-8b:latest").trim(),
    embedModel: (Deno.env.get("OLLAMA_EMBED_MODEL") || Deno.env.get("OLLAMA_EMBEDDING_MODEL") || "nomic-embed-text:latest").trim(),
    embedDimensions: intEnv("OLLAMA_EMBED_DIMENSIONS", 768, 64, 4096),
    numGpu: intEnv("OLLAMA_NUM_GPU", intEnv("OLLAMA_GPU_LAYERS", 15, 0, 256), 0, 256),
    numCtx: intEnv("OLLAMA_NUM_CTX", 2048, 256, 32768),
    numBatch: intEnv("OLLAMA_NUM_BATCH", 128, 16, 2048),
    keepAlive: intEnv("OLLAMA_KEEP_ALIVE", -1, -1, 86400),
    maxConcurrent: intEnv("OLLAMA_MAX_CONCURRENT", intEnv("OLLAMA_MAX_CONCURRENCY", 1, 1, 1), 1, 1),
    connectTimeoutMs: intEnv("OLLAMA_CONNECT_TIMEOUT_MS", 15000, 2000, 60000),
    coldStartTimeoutMs,
    streamIdleTimeoutMs,
    maxExecutionMs,
    inferenceTimeoutMs: maxExecutionMs,
    embedTimeoutMs: intEnv("OLLAMA_EMBED_TIMEOUT_MS", 90000, 5000, 140000),
  };
}

function encodeBasicAuth(user: string, pass: string): string {
  const bytes = new TextEncoder().encode(`${user}:${pass}`);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return "Basic " + btoa(binary);
}

export function ollamaHeaders(cfg: OllamaConfig): HeadersInit {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "Accept": "application/json, application/x-ndjson",
    "ngrok-skip-browser-warning": "true",
    "User-Agent": "ThinkFrame-AI-Backend/1.0",
  };
  if (cfg.password) {
    headers["Authorization"] = encodeBasicAuth(cfg.username, cfg.password);
  }
  return headers;
}

export function resolveModeConfig(mode: string | undefined, maxExecutionMs = 132000): {
  mode: ResponseMode;
  think: boolean;
  numPredict: number;
  instruction: string;
} {
  if (mode === "fast") {
    return {
      mode: "fast",
      think: false,
      numPredict: 480,
      instruction: "Respond concisely and directly.",
    };
  }
  if (mode === "deep") {
    const deepPredict = maxExecutionMs >= 240000 ? 1280 : 720;
    return {
      mode: "deep",
      think: true,
      numPredict: deepPredict,
      instruction: "Reason systematically but concisely inside internal thinking (under 110 words), then immediately write a complete, structured, verified response.",
    };
  }
  return {
    mode: "standard",
    think: true,
    numPredict: 680,
    instruction: "Keep internal thinking very brief (2-3 short sentences, under 45 words), then give the full, complete, well-structured answer without cutting off.",
  };
}

export function mergeContinuationText(existingPartial: string, appended: string): string {
  const base = String(existingPartial || "");
  const next = String(appended || "");
  if (!base.trim()) return next;
  if (!next.trim()) return base;

  // Trim exact character suffix/prefix overlap (handles repeated trailing phrase or broken table/equation start).
  const maxOverlap = Math.min(base.length, next.length, 240);
  let overlapLen = 0;
  for (let len = maxOverlap; len >= 12; len--) {
    if (base.slice(-len) === next.slice(0, len)) {
      overlapLen = len;
      break;
    }
  }
  let cleanNext = overlapLen > 0 ? next.slice(overlapLen) : next;

  // Also strip repeated trailing full line or duplicate markdown table header line if Ollama restarted the current block.
  const baseLines = base.trimEnd().split(/\r?\n/);
  const lastBaseLine = baseLines[baseLines.length - 1]?.trim();
  const nextLines = cleanNext.replace(/^\r?\n+/, "").split(/\r?\n/);
  if (lastBaseLine && lastBaseLine.length >= 8 && nextLines[0]?.trim() === lastBaseLine) {
    cleanNext = nextLines.slice(1).join("\n");
  }
  if (!cleanNext) return base;

  const baseEndsNewline = /[\r\n]$/.test(base);
  const baseEndsWordOrPunct = /[A-Za-z0-9\\})*_`|]$/.test(base);
  const nextStartsSpaceOrNewline = /^[\s\r\n.,;:!?)]/.test(cleanNext);
  if (!baseEndsNewline && baseEndsWordOrPunct && !nextStartsSpaceOrNewline && /^\s*[|#-]\s/.test(cleanNext)) {
    return base + "\n" + cleanNext;
  }
  return base + cleanNext;
}

export function buildContinueMessages(
  systemPrompt: string,
  referenceContent: string | null,
  history: Array<{ role: string; content: string }>,
  existingPartial: string,
  numCtx: number,
): Array<{ role: string; content: string }> {
  const tail = existingPartial.length > 1400 ? existingPartial.slice(-1400) : existingPartial;
  const continueSystem = [
    systemPrompt,
    "Continuation mode (application-level continuation; Ollama does not resume raw KV cache): continue your immediately preceding incomplete assistant answer cleanly from the exact last character.",
    "Do NOT repeat greetings, introductions, previously stated steps, or earlier Markdown table headers. Complete any open equation, sentence, code block, or table, then finish the remaining answer.",
  ].join(" ");
  const boundedHistory = history.slice(-6);
  const trimmed = trimMessagesToContextBudget(continueSystem, referenceContent, boundedHistory, numCtx, tail.length + 200);
  trimmed.push({ role: "assistant", content: tail });
  trimmed.push({
    role: "user",
    content: "Continue seamlessly from the exact character where your previous message stopped without repeating any earlier text.",
  });
  return trimmed;
}

function isNgrokOfflineBody(bodyText: string): boolean {
  return /ERR_NGROK_|ngrok|tunnel .* not found|<!doctype html|<html/i.test(bodyText);
}

export async function classifyHttpError(res: Response): Promise<OllamaError> {
  const body = await res.text().catch(() => "");
  if (res.status === 401 || res.status === 403) {
    return new OllamaError("auth_failed", 502, "Ollama tunnel authentication failed. Verify backend Basic Auth secrets.", false);
  }
  if (res.status === 429) {
    return new OllamaError("busy", 429, "Ollama server is busy. Please retry shortly.", true);
  }
  if (isNgrokOfflineBody(body) || res.status === 502 || res.status === 503 || res.status === 504) {
    return new OllamaError("tunnel_offline", 503, "Ollama tunnel is offline or reconnecting. Verify ngrok and Ollama are running.", true);
  }
  if (res.status === 404) {
    return new OllamaError("model_unavailable", 404, "Requested Ollama model or endpoint was not found.", false);
  }
  return new OllamaError("ollama_error", 502, `Ollama returned HTTP ${res.status}.`, res.status >= 500);
}

export function classifyTransportError(err: unknown, timedOut: boolean): OllamaError {
  if (err instanceof OllamaError) return err;
  if (timedOut || (err instanceof DOMException && err.name === "AbortError")) {
    return new OllamaError("timeout", 504, "Ollama request timed out (cold start or long inference). Please try again.", true);
  }
  return new OllamaError("tunnel_offline", 503, "Cannot reach the Ollama tunnel. Check that ngrok and Ollama are online.", true);
}

export interface ModelDiscovery {
  online: boolean;
  tunnel_status: "online" | "tunnel_offline" | "auth_failed" | "misconfigured" | "timeout" | "busy";
  configured: boolean;
  chat_models: string[];
  all_models: string[];
  loaded_models: string[];
  ps_blocked?: boolean;
  default_chat_model: string;
  embedding_model: string;
  embedding_available: boolean;
  message?: string;
}

const blockedPsUrls = new Set<string>();

function isEmbedOnlyModel(name: string): boolean {
  return /embed|bge-|e5-|minilm/i.test(name);
}

export async function discoverModels(cfg: OllamaConfig): Promise<ModelDiscovery> {
  if (!cfg.configured) {
    return {
      online: false,
      tunnel_status: "misconfigured",
      configured: false,
      chat_models: [],
      all_models: [],
      loaded_models: [],
      default_chat_model: cfg.chatModel,
      embedding_model: cfg.embedModel,
      embedding_available: false,
      message: "Backend Ollama Basic Auth password secret is not configured.",
    };
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), cfg.connectTimeoutMs);
  let timedOut = false;
  const onAbort = () => { timedOut = true; };
  controller.signal.addEventListener("abort", onAbort, { once: true });

  try {
    const tagsRes = await fetch(`${cfg.baseUrl}/api/tags`, {
      method: "GET",
      headers: ollamaHeaders(cfg),
      signal: controller.signal,
    });
    if (!tagsRes.ok) {
      const err = await classifyHttpError(tagsRes);
      const statusMap: Record<string, ModelDiscovery["tunnel_status"]> = {
        auth_failed: "auth_failed",
        busy: "busy",
        timeout: "timeout",
      };
      return {
        online: false,
        tunnel_status: statusMap[err.code] ?? "tunnel_offline",
        configured: true,
        chat_models: [],
        all_models: [],
        loaded_models: [],
        default_chat_model: cfg.chatModel,
        embedding_model: cfg.embedModel,
        embedding_available: false,
        message: err.message,
      };
    }

    const contentType = tagsRes.headers.get("content-type") || "";
    const rawText = await tagsRes.text();
    if (!contentType.includes("json") && isNgrokOfflineBody(rawText)) {
      return {
        online: false,
        tunnel_status: "tunnel_offline",
        configured: true,
        chat_models: [],
        all_models: [],
        loaded_models: [],
        default_chat_model: cfg.chatModel,
        embedding_model: cfg.embedModel,
        embedding_available: false,
        message: "Ollama tunnel returned an ngrok error page.",
      };
    }

    const parsed = JSON.parse(rawText);
    const items = Array.isArray(parsed?.models) ? parsed.models : [];
    const names = new Set<string>();
    for (const item of items) {
      const name = typeof item?.name === "string" ? item.name : typeof item?.model === "string" ? item.model : "";
      if (name.length > 0 && name.length <= 256) names.add(name);
    }
    const allModels = [...names].sort((a, b) => a.localeCompare(b));
    const chatCandidates = allModels.filter((n) => !isEmbedOnlyModel(n));
    const chatModels = chatCandidates.length ? chatCandidates : allModels;
    // Prefer configured default chat model first in list.
    chatModels.sort((a, b) => {
      if (a === cfg.chatModel) return -1;
      if (b === cfg.chatModel) return 1;
      return a.localeCompare(b);
    });

    // Best-effort /api/ps probe for warm/cold indicator; never treat 403/404 as offline.
    let loadedModels: string[] = [];
    let psBlocked = blockedPsUrls.has(cfg.baseUrl);
    if (!psBlocked) {
      try {
        const psCtrl = new AbortController();
        const psTimer = setTimeout(() => psCtrl.abort(), 3500);
        try {
          const psRes = await fetch(`${cfg.baseUrl}/api/ps`, {
            method: "GET",
            headers: ollamaHeaders(cfg),
            signal: psCtrl.signal,
          });
          if (psRes.status === 403 || psRes.status === 404) {
            psBlocked = true;
            blockedPsUrls.add(cfg.baseUrl);
          } else if (psRes.ok) {
            const psData = await psRes.json();
            if (Array.isArray(psData?.models)) {
              loadedModels = psData.models
                .map((m: Record<string, unknown>) => (typeof m?.name === "string" ? m.name : typeof m?.model === "string" ? m.model : ""))
                .filter(Boolean);
            }
          }
        } finally {
          clearTimeout(psTimer);
        }
      } catch {
        // Non-fatal; /api/tags already confirmed Ollama is online.
      }
    }

    return {
      online: true,
      tunnel_status: "online",
      configured: true,
      chat_models: chatModels,
      all_models: allModels,
      loaded_models: loadedModels,
      ps_blocked: psBlocked,
      default_chat_model: cfg.chatModel,
      embedding_model: cfg.embedModel,
      embedding_available: allModels.includes(cfg.embedModel),
    };
  } catch (err) {
    const classified = classifyTransportError(err, timedOut);
    return {
      online: false,
      tunnel_status: classified.code === "timeout" ? "timeout" : "tunnel_offline",
      configured: true,
      chat_models: [],
      all_models: [],
      loaded_models: [],
      default_chat_model: cfg.chatModel,
      embedding_model: cfg.embedModel,
      embedding_available: false,
      message: classified.message,
    };
  } finally {
    clearTimeout(timer);
    controller.signal.removeEventListener("abort", onAbort);
  }
}

export async function embedTexts(
  cfg: OllamaConfig,
  inputs: string[],
  externalSignal?: AbortSignal,
): Promise<number[][]> {
  if (!cfg.configured) {
    throw new OllamaError("misconfigured", 500, "Backend Ollama Basic Auth password secret is not configured.", false);
  }
  if (!inputs.length) return [];

  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, cfg.embedTimeoutMs);

  const forwardAbort = () => controller.abort();
  externalSignal?.addEventListener("abort", forwardAbort, { once: true });

  try {
    const res = await fetch(`${cfg.baseUrl}/api/embed`, {
      method: "POST",
      headers: ollamaHeaders(cfg),
      body: JSON.stringify({
        model: cfg.embedModel,
        input: inputs.length === 1 ? inputs[0] : inputs,
        keep_alive: "5m",
        options: {
          num_ctx: cfg.numCtx,
          num_batch: cfg.numBatch,
        },
      }),
      signal: controller.signal,
    });
    if (!res.ok) throw await classifyHttpError(res);

    const data = await res.json();
    const vectors: unknown = data?.embeddings;
    if (!Array.isArray(vectors) || vectors.length !== inputs.length) {
      throw new OllamaError("invalid_response", 502, "Ollama embedding response count mismatch.", false);
    }
    const validated: number[][] = [];
    for (const vec of vectors) {
      if (!Array.isArray(vec) || vec.length !== cfg.embedDimensions) {
        throw new OllamaError(
          "dimension_mismatch",
          502,
          `Expected ${cfg.embedDimensions}-dimensional embedding vector, received ${Array.isArray(vec) ? vec.length : "invalid"}.`,
          false,
        );
      }
      for (const n of vec) {
        if (typeof n !== "number" || !Number.isFinite(n)) {
          throw new OllamaError("invalid_response", 502, "Embedding vector contained non-finite values.", false);
        }
      }
      validated.push(vec as number[]);
    }
    return validated;
  } catch (err) {
    throw classifyTransportError(err, timedOut);
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener("abort", forwardAbort);
  }
}

// TFM-1.0 transport policy. The caller must select and persist the actual engine.
export function selectTFMEngine(question: string, hasImages: boolean, mode: ResponseMode): string {
  if (!hasImages) return "tfm-8b:latest";
  const advanced = mode === "deep" || /\b(?:compare|complex|detailed|reason|solve|calculate|evaluate|analyze|analyse|debug|prove|derive|optimize)\b/i.test(question);
  return advanced ? "qwen3-vl:8b-thinking" : "qwen3-vl:4b-instruct";
}

export function applyTFMTransportPolicy(body: Record<string, unknown>): void {
  const model = String(body.model || "").toLowerCase();
  if (model !== "qwen3-vl:4b-instruct" && model !== "qwen3-vl:8b-thinking") return;
  const options = body.options as Record<string, unknown>;
  options.num_ctx = 4096;
  // Let Ollama schedule GPU offload for vision models, rather than forcing the text-model setting.
  delete options.num_gpu;
  body.keep_alive = 900;
  if (model === "qwen3-vl:4b-instruct") delete body.think;
}

export interface ChatMessage {
  role: string;
  content: string;
  images?: string[];
  tool_calls?: Array<Record<string, unknown>>;
  tool_name?: string;
}

export function trimMessagesToContextBudget(
  systemPrompt: string,
  referenceContent: string | null,
  history: Array<{ role: string; content: string }>,
  numCtx: number,
  reserveChars = 0,
): Array<{ role: string; content: string }> {
  // Approximate character budget (~3 chars/token conservative safety margin inside num_ctx=2048).
  const totalBudget = Math.max(2400, Math.floor(numCtx * 2.8) - Math.max(0, reserveChars));
  let remaining = totalBudget - systemPrompt.length;
  const messages: Array<{ role: string; content: string }> = [{ role: "system", content: systemPrompt }];

  let refMsg: { role: string; content: string } | null = null;
  if (referenceContent) {
    const cappedRef = referenceContent.slice(0, Math.min(2200, Math.floor(remaining * 0.4)));
    refMsg = { role: "user", content: cappedRef };
    remaining -= cappedRef.length;
  }

  const kept: Array<{ role: string; content: string }> = [];
  for (let i = history.length - 1; i >= 0; i--) {
    const msg = history[i];
    if (!msg || (msg.role !== "user" && msg.role !== "assistant") || typeof msg.content !== "string") continue;
    if (msg.content.length > remaining && kept.length > 0) break;
    const content = msg.content.length > remaining ? msg.content.slice(-Math.max(256, remaining)) : msg.content;
    kept.push({ role: msg.role, content });
    remaining -= content.length;
    if (remaining <= 0) break;
  }
  kept.reverse();

  if (refMsg) messages.push(refMsg);
  messages.push(...kept);
  return messages;
}

export async function isModelResident(
  cfg: OllamaConfig,
  model: string,
  externalSignal?: AbortSignal,
): Promise<boolean | null> {
  if (!cfg.configured || !model || blockedPsUrls.has(cfg.baseUrl)) return null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1500);
  const onAbort = () => controller.abort();
  externalSignal?.addEventListener("abort", onAbort, { once: true });
  try {
    const res = await fetch(`${cfg.baseUrl}/api/ps`, {
      method: "GET",
      headers: ollamaHeaders(cfg),
      signal: controller.signal,
    });
    if (res.status === 403 || res.status === 404) {
      blockedPsUrls.add(cfg.baseUrl);
      return null;
    }
    if (!res.ok) return null;
    const data = await res.json().catch(() => null);
    if (!data || !Array.isArray(data.models)) return null;
    const target = model.toLowerCase();
    return data.models.some((m: Record<string, unknown>) => {
      const name = String(m?.name || m?.model || "").toLowerCase();
      return name === target || name === `${target}:latest` || name.replace(/:latest$/, "") === target.replace(/:latest$/, "");
    });
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener("abort", onAbort);
  }
}

export interface StreamCallbacks {
  onThinking?: (timing: { firstThinkingMs: number }) => void;
  onThinkingActivity?: (thinkingChars: number) => void;
  onGenerating?: (timing: { firstAnswerMs: number; thinkingMs: number | null }) => void;
  onDelta: (text: string) => void;
  onStats?: (stats: Record<string, number>) => void;
}

export interface StreamChatResult {
  content: string;
  thinkingChars: number;
  toolCalls: Array<Record<string, unknown>>;
  stats: Record<string, number | string | boolean>;
  ttftMs: number | null;
  firstThinkingMs: number | null;
  firstAnswerMs: number | null;
  thinkingMs: number | null;
  answerMs: number | null;
  generationMs: number;
  doneReason: string;
  truncated: boolean;
  lastEventType: string;
  terminationReason: string;
}

type TimeoutReason = "cold_start_timeout" | "stream_idle_timeout" | "edge_budget_exceeded" | null;

export async function streamOllamaChat(
  cfg: OllamaConfig,
  params: {
    model: string;
    messages: ChatMessage[];
    mode: ResponseMode;
    tools?: Record<string, unknown>[];
    format?: Record<string, unknown>;
    think?: boolean;
    numPredict?: number;
    bufferContent?: boolean;
    deadlineMs?: number;
  },
  callbacks: StreamCallbacks,
  externalSignal: AbortSignal,
): Promise<StreamChatResult> {
  if (!cfg.configured) {
    throw new OllamaError("misconfigured", 500, "Backend Ollama Basic Auth password secret is not configured.", false);
  }
  const effectiveMaxExec = Math.max(15000, params.deadlineMs ?? cfg.maxExecutionMs);
  const modeCfg = resolveModeConfig(params.mode, cfg.maxExecutionMs);
  const effectiveThink = params.think !== undefined ? params.think : modeCfg.think;
  const effectiveNumPredict = params.numPredict !== undefined ? params.numPredict : modeCfg.numPredict;
  const controller = new AbortController();
  let timeoutReason: TimeoutReason = null;
  let streamStarted = false;

  const abortWithReason = (reason: Exclude<TimeoutReason, null>) => {
    if (!timeoutReason) timeoutReason = reason;
    controller.abort();
  };

  // Separate timeout 1: Total execution deadline inside Edge Function budget.
  const maxExecTimer = setTimeout(() => abortWithReason("edge_budget_exceeded"), effectiveMaxExec);

  // Separate timeout 2: Initial HTTP headers / cold model loading wait before streaming begins.
  let connectTimer: ReturnType<typeof setTimeout> | null = setTimeout(
    () => abortWithReason("cold_start_timeout"),
    Math.min(cfg.coldStartTimeoutMs, effectiveMaxExec),
  );

  // Separate timeout 3: Per-chunk stream inactivity (O(1) timestamp touch, single interval check).
  let lastStreamActivityAt = performance.now();
  const idleCheckIntervalMs = Math.max(25, Math.min(2000, Math.floor(cfg.streamIdleTimeoutMs / 4)));
  let idleTimer: ReturnType<typeof setInterval> | null = null;
  const startIdleWatch = () => {
    lastStreamActivityAt = performance.now();
    if (!idleTimer) {
      idleTimer = setInterval(() => {
        if (performance.now() - lastStreamActivityAt >= cfg.streamIdleTimeoutMs) {
          abortWithReason("stream_idle_timeout");
        }
      }, idleCheckIntervalMs);
    }
  };
  const touchStreamIdle = () => {
    lastStreamActivityAt = performance.now();
  };

  const forwardAbort = () => controller.abort();
  if (externalSignal.aborted) {
    clearTimeout(maxExecTimer);
    if (connectTimer) clearTimeout(connectTimer);
    throw new OllamaError("cancelled", 499, "Generation cancelled.", false);
  }
  externalSignal.addEventListener("abort", forwardAbort, { once: true });

  const requestStartedAt = performance.now();
  let ttftMs: number | null = null;
  let firstThinkingAt: number | null = null;
  let firstThinkingMs: number | null = null;
  let firstAnswerAt: number | null = null;
  let firstAnswerMs: number | null = null;
  let measuredThinkingMs: number | null = null;
  let thinkingChars = 0;
  const contentParts: string[] = [];
  const toolCalls: Array<Record<string, unknown>> = [];
  let finalStats: Record<string, number | string | boolean> = {};
  let lastEventType = "headers";
  let lastEventAtMs: number | null = null;
  let observedDoneReason: string | null = null;

  const attachPartial = (err: OllamaError): OllamaError => {
    const partial = contentParts.join("");
    if (partial.length > 0) err.partialContent = partial;
    const partialStats: Record<string, number | string | boolean> = {
      ...(Object.keys(finalStats).length > 0 ? finalStats : {}),
      last_event_type: lastEventType,
      termination_reason: err.code === "edge_budget_timeout" ? "edge_budget_exceeded" : err.code,
    };
    if (lastEventAtMs !== null) partialStats.last_event_ms = lastEventAtMs;
    if (observedDoneReason) partialStats.done_reason = observedDoneReason;
    if (firstThinkingMs !== null) partialStats.first_thinking_ms = firstThinkingMs;
    if (firstAnswerMs !== null) partialStats.first_answer_ms = firstAnswerMs;
    if (measuredThinkingMs !== null) partialStats.thinking_ms = measuredThinkingMs;
    err.partialStats = partialStats as Record<string, number>;
    return err;
  };

  const makeTimeoutError = (reason: Exclude<TimeoutReason, null>): OllamaError => {
    const hasPartial = contentParts.length > 0;
    const tagStats = (err: OllamaError): OllamaError => {
      const attached = attachPartial(err);
      attached.partialStats = {
        ...(attached.partialStats || {}),
        termination_reason: reason as unknown as number,
      };
      return attached;
    };
    if (reason === "edge_budget_exceeded") {
      return tagStats(
        new OllamaError(
          "timeout",
          504,
          hasPartial
            ? "Reached the Edge Function execution limit while streaming. Partial answer preserved â€” click Continue response or Retry."
            : "Reasoning exceeded the Edge Function execution limit (150s ceiling). Retry for automatic adjustment or ask a more focused question.",
          true,
        ),
      );
    }
    if (reason === "stream_idle_timeout") {
      return tagStats(
        new OllamaError(
          "timeout",
          504,
          hasPartial
            ? "Ollama paused mid-stream. Partial answer preserved â€” click Continue response or Retry."
            : "Ollama became inactive before completing a response. Please retry.",
          true,
        ),
      );
    }
    return tagStats(
      new OllamaError(
        "timeout",
        504,
        "Timed out waiting for Ollama model warm-up / cold start. Please retry now that the model is loading.",
        true,
      ),
    );
  };

  try {
    const reqBody: Record<string, unknown> = {
      model: params.model,
      messages: params.messages,
      stream: true,
      think: effectiveThink,
      keep_alive: cfg.keepAlive,
      options: {
        num_gpu: cfg.numGpu,
        num_ctx: cfg.numCtx,
        num_batch: cfg.numBatch,
        num_predict: effectiveNumPredict,
      },
    };
    applyTFMTransportPolicy(reqBody);
    if (params.tools && params.tools.length > 0) {
      reqBody.tools = params.tools;
    }
    if (params.format) {
      reqBody.format = params.format;
    }

    const res = await fetch(`${cfg.baseUrl}/api/chat`, {
      method: "POST",
      headers: ollamaHeaders(cfg),
      body: JSON.stringify(reqBody),
      signal: controller.signal,
    });

    if (connectTimer) {
      clearTimeout(connectTimer);
      connectTimer = null;
    }

    if (!res.ok) throw await classifyHttpError(res);
    if (!res.body) throw new OllamaError("invalid_response", 502, "Ollama returned an empty stream.", true);

    streamStarted = true;
    startIdleWatch();

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let thinkingSignaled = false;
    let generatingSignaled = false;
    let totalChars = 0;

    const processLine = (rawLine: string): boolean => {
      const line = rawLine.trim();
      if (!line) return false;
      let event: Record<string, unknown>;
      try {
        event = JSON.parse(line);
      } catch {
        if (isNgrokOfflineBody(line)) {
          throw attachPartial(new OllamaError("tunnel_offline", 503, "Ngrok tunnel disconnected mid-stream.", true));
        }
        throw attachPartial(new OllamaError("invalid_response", 502, "Invalid JSON chunk received from Ollama.", false));
      }

      if (event.error) {
        throw attachPartial(new OllamaError("ollama_error", 502, `Ollama reported an error: ${String(event.error)}`, false));
      }

      const msg = (event.message && typeof event.message === "object") ? event.message as Record<string, unknown> : {};
      if (typeof msg.thinking === "string" && msg.thinking.length > 0) {
        // Treat thinking chunks strictly as active inference, resetting stream idle timeout cleanly.
        touchStreamIdle();
        thinkingChars += msg.thinking.length;
        const now = performance.now();
        lastEventType = "thinking";
        lastEventAtMs = Math.round(now - requestStartedAt);
        if (firstThinkingAt === null) {
          firstThinkingAt = now;
          firstThinkingMs = Math.round(now - requestStartedAt);
        }
        if (ttftMs === null) ttftMs = Math.round(now - requestStartedAt);
        if (!thinkingSignaled && !generatingSignaled) {
          thinkingSignaled = true;
          callbacks.onThinking?.({ firstThinkingMs: firstThinkingMs! });
        }
        callbacks.onThinkingActivity?.(thinkingChars);
      }
      if (Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
        touchStreamIdle();
        const now = performance.now();
        lastEventType = "tool_calls";
        lastEventAtMs = Math.round(now - requestStartedAt);
        if (firstAnswerAt === null) {
          firstAnswerAt = now;
          firstAnswerMs = Math.round(now - requestStartedAt);
          if (firstThinkingAt !== null && measuredThinkingMs === null) {
            measuredThinkingMs = Math.max(0, Math.round(now - firstThinkingAt));
          }
        }
        if (ttftMs === null) ttftMs = Math.round(now - requestStartedAt);
        for (const tc of msg.tool_calls) {
          if (tc && typeof tc === "object") toolCalls.push(tc as Record<string, unknown>);
        }
      }
      if (typeof msg.content === "string" && msg.content.length > 0) {
        touchStreamIdle();
        const now = performance.now();
        lastEventType = "content";
        lastEventAtMs = Math.round(now - requestStartedAt);
        if (firstAnswerAt === null) {
          firstAnswerAt = now;
          firstAnswerMs = Math.round(now - requestStartedAt);
          if (firstThinkingAt !== null && measuredThinkingMs === null) {
            measuredThinkingMs = Math.max(0, Math.round(now - firstThinkingAt));
          }
        }
        if (ttftMs === null) ttftMs = Math.round(now - requestStartedAt);
        if (!generatingSignaled) {
          generatingSignaled = true;
          if (!params.bufferContent) {
            callbacks.onGenerating?.({ firstAnswerMs: firstAnswerMs!, thinkingMs: measuredThinkingMs });
          }
        }
        totalChars += msg.content.length;
        if (totalChars > 131072) {
          throw attachPartial(new OllamaError("response_limit", 413, "Model response exceeded 128 KB limit.", false));
        }
        contentParts.push(msg.content);
        if (!params.bufferContent) callbacks.onDelta(msg.content);
      }
      if (event.done === true) {
        const now = performance.now();
        lastEventType = "done";
        lastEventAtMs = Math.round(now - requestStartedAt);
        if (firstThinkingAt !== null && measuredThinkingMs === null) {
          measuredThinkingMs = Math.max(0, Math.round(now - firstThinkingAt));
        }
        const answerMs = firstAnswerAt !== null ? Math.max(0, Math.round(now - firstAnswerAt)) : null;
        observedDoneReason = typeof event.done_reason === "string" && event.done_reason.trim()
          ? event.done_reason.trim()
          : "stop";
        const isTruncated = observedDoneReason === "length";
        const stats: Record<string, number | string | boolean> = {
          done_reason: observedDoneReason,
          truncated: isTruncated,
          last_event_type: "done",
          last_event_ms: lastEventAtMs,
          termination_reason: isTruncated ? "token_budget_exhausted" : "completed",
        };
        for (const key of ["eval_count", "eval_duration", "total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration"]) {
          const val = event[key];
          if (typeof val === "number" && Number.isFinite(val) && val >= 0 && val <= 1e15) {
            stats[key] = val;
          }
        }
        if (typeof stats.eval_count === "number" && typeof stats.eval_duration === "number" && stats.eval_duration > 0) {
          stats.tokens_per_sec = Number((stats.eval_count / (stats.eval_duration / 1e9)).toFixed(2));
        }
        if (ttftMs !== null) stats.ttft_ms = ttftMs;
        if (firstThinkingMs !== null) stats.first_thinking_ms = firstThinkingMs;
        if (firstAnswerMs !== null) stats.first_answer_ms = firstAnswerMs;
        if (measuredThinkingMs !== null) stats.thinking_ms = measuredThinkingMs;
        if (answerMs !== null) stats.answer_ms = answerMs;
        finalStats = stats;
        callbacks.onStats?.(stats as Record<string, number>);
        return true;
      }
      return false;
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        touchStreamIdle();
        buffer += decoder.decode(value, { stream: true });
        if (buffer.length > 1_000_000) {
          throw attachPartial(new OllamaError("response_limit", 502, "Oversized NDJSON line from Ollama.", false));
        }
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (processLine(line)) {
            const answerMs = firstAnswerAt !== null ? Math.max(0, Math.round(performance.now() - firstAnswerAt)) : null;
            const resolvedDone = observedDoneReason || "stop";
            return {
              content: contentParts.join(""),
              thinkingChars,
              toolCalls,
              stats: finalStats,
              ttftMs,
              firstThinkingMs,
              firstAnswerMs,
              thinkingMs: measuredThinkingMs,
              answerMs,
              generationMs: Math.round(performance.now() - requestStartedAt),
              doneReason: resolvedDone,
              truncated: resolvedDone === "length",
              lastEventType,
              terminationReason: resolvedDone === "length" ? "token_budget_exhausted" : "completed",
            };
          }
        }
      }
      buffer += decoder.decode();
      if (buffer.trim() && processLine(buffer)) {
        const answerMs = firstAnswerAt !== null ? Math.max(0, Math.round(performance.now() - firstAnswerAt)) : null;
        const resolvedDone = observedDoneReason || "stop";
        return {
          content: contentParts.join(""),
          thinkingChars,
          toolCalls,
          stats: finalStats,
          ttftMs,
          firstThinkingMs,
          firstAnswerMs,
          thinkingMs: measuredThinkingMs,
          answerMs,
          generationMs: Math.round(performance.now() - requestStartedAt),
          doneReason: resolvedDone,
          truncated: resolvedDone === "length",
          lastEventType,
          terminationReason: resolvedDone === "length" ? "token_budget_exhausted" : "completed",
        };
      }
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }

    if (timeoutReason) {
      throw makeTimeoutError(timeoutReason);
    }
    if (externalSignal.aborted) {
      throw attachPartial(new OllamaError("cancelled", 499, "Generation cancelled.", false));
    }
    throw attachPartial(new OllamaError("stream_interrupted", 502, "Ollama stream ended before completion.", true));
  } catch (err) {
    if (timeoutReason) {
      throw makeTimeoutError(timeoutReason);
    }
    if (externalSignal.aborted) {
      throw attachPartial(new OllamaError("cancelled", 499, "Generation cancelled.", false));
    }
    if (err instanceof OllamaError) {
      throw attachPartial(err);
    }
    if (streamStarted) {
      throw attachPartial(
        new OllamaError(
          "stream_interrupted",
          502,
          contentParts.length > 0
            ? "Connection interrupted mid-stream. Partial answer preserved â€” click Retry to continue."
            : "Connection interrupted while streaming from Ollama. Please retry.",
          true,
        ),
      );
    }
    throw classifyTransportError(err, false);
  } finally {
    clearTimeout(maxExecTimer);
    if (connectTimer) clearTimeout(connectTimer);
    if (idleTimer) clearInterval(idleTimer);
    externalSignal.removeEventListener("abort", forwardAbort);
  }
}

