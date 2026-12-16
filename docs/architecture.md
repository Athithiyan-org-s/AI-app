# AI App architecture

## Supabase workspace

The bundled browser client signs in with Supabase Auth. Normal reads use the signed-in user’s JWT and table-level grants. The `workspace` Edge Function verifies the JWT with Auth (`auth.getUser`) and executes direct Ollama discovery (`/api/tags`, `/api/ps`), streaming chat (`/api/chat` with Fast/Standard/Deep thinking modes), and batch document/memory embeddings (`/api/embed`, 768 dimensions) against the configured authenticated Ollama HTTPS endpoint using backend-only secrets (`OLLAMA_BASE_URL`, `OLLAMA_BASIC_AUTH_USER`, `OLLAMA_BASIC_AUTH_PASSWORD`).

PostgreSQL stores the user turn and its generation job in a single transaction via owner-scoped `direct_*` RPCs (and optional `backend_*` RPCs). A single-row `workspace_private.inference_slots` lease and `one_active_direct_inference` index enforce bounded global concurrency (`1` simultaneous direct inference/embedding request), per-minute burst rate limits (`12/min`), and hourly quotas (`60/hr`) with expiring leases renewed by 4-second heartbeats. Streaming begins immediately with status heartbeats to stay well clear of Supabase's 150s request idle timeout, and `OLLAMA_INFERENCE_TIMEOUT_MS` (default 130s, configurable up to 385s on Paid plans) ensures clean error recovery before the 150s/400s wall-clock ceiling. Cancellation (`req.signal`, stream abort, or `workspace_cancel`) aborts the upstream Ollama HTTP request, releases the concurrency slot, and prevents incomplete replies from persisting. When direct Ollama is unconfigured and a paired worker is online, the Edge Function falls back to the optional `ai_app.cloud_worker` lease-polling architecture (`worker_*` RPCs).

Realtime notifications wake the browser’s event reader. An attempt-scoped sequence cursor and polling fallback recover missed notifications. Rendering uses the existing Markdown and chat components. A generation result, revision history, usage and final status commit together.

The private bucket uses owner/attachment UUID paths. Only a paired worker with an active document job can download another identity’s object. Documents are bounded at upload and extraction, split into overlapping chunks and indexed with a versioned embedding model. User memory is opt-in. Context retrieval combines PostgreSQL text ranking with cosine similarity over owner-filtered candidates. Document and memory content enters the model as reference text. Workers expose no model-directed tools. This bounds what generated content can do, while instruction-following errors remain possible.

A workspace may reserve 40 files of up to 5 MiB each, 500 memories and 100 projects. Job creation is serialized per owner and capped at 60 per hour. A single conversation permits one active job. The database tests exercise the ownership policies with two owner identities and a third worker identity.

## Legacy offline foundation

Local single-user web application; UI and API share one origin. Python 3.10+ standard library, no npm build or framework dependencies. Use a modular monolith until independent scaling is required.

    Browser (HTML/CSS/JS)
        | HTTP JSON / NDJSON answer deltas
    Python HTTP API
        | validation / generation lock / context assembly
        +--> SQLite: chats, messages
        +--> Model provider adapter
              +--> Ollama /api/chat
              +--> Explicit demo provider

Conversation IDs are server-generated. The browser sends a chat ID and new message only; it cannot insert system or assistant roles into context. The API constructs context from stored messages plus a system instruction. Context is capped at 20 recent messages and 32,000 characters; this is an approximate character bound, not model-token accounting. The Ollama adapter requests up to 1,024 generated tokens. Output is displayed as plain text, never injected as HTML. No model tool calls or file access are enabled.

## API contracts

| Method | Route | Purpose |
| --- | --- | --- |
| GET | /api/config | Configured provider and model label (not a health probe) |
| GET | /api/chats | List local chats |
| POST | /api/chats | Create chat with empty JSON object |
| GET | /api/chats/{id} | Read chat and ordered messages |
| PATCH | /api/chats/{id} | Rename with title |
| DELETE | /api/chats/{id} | Delete chat and its messages |
| POST | /api/chat | Generate from chat_id and message |

Generation responds with newline-delimited JSON events: delta (text), done, or error (message). The user turn is committed before generation. Only a fully completed nonempty assistant response is persisted. Stopping the browser request closes its stream; the provider may continue until a write detects the disconnect or its read timeout occurs. This is not guaranteed immediate model cancellation. A concurrent generation returns 409; provider failures are shown explicitly. User turns remain saved after provider failure.

## Storage and security

- SQLite WAL, foreign keys and cascading message deletion; parameterized SQL.
- Bind to 127.0.0.1, reject unexpected Host and cross-origin requests, enforce JSON request and input limits.
- Content Security Policy and text-only rendering. No cloud API keys or user-supplied model URLs.
- Store data locally (ignored by Git). Chat content is not encrypted at rest by this starter; protect the OS account and disk. Local processes can access the service. Do not expose it publicly.
- No authentication, per-user access control, backups, distributed rate limits, or formal deletion guarantees for disk remnants yet.

## Planned evolution (not implemented)

1. UI: Markdown and syntax highlighting with a vetted sanitizer, model selection, retry/edit, accessibility and browser regression tests.
2. Identity: authentication, sessions, tenant ownership, PostgreSQL migrations, deletion/export and retention controls.
3. Gateway: provider registry for OpenAI-compatible models and custom ThinkFrame inference, routing, model health, streaming cancellation, per-user budgets, measured token limits and telemetry.
4. Knowledge: private document uploads, scanning, parsing, chunking, embeddings, hybrid retrieval and grounded citations. Enforce ownership before retrieval and treat retrieved text as untrusted.
5. Tools: allowlisted tools, validated arguments, budgets, audit logs, explicit user approval for impactful actions. Web search and code execution are separate services, not raw model capabilities.
6. Production: TLS, secret management, dependency and security checks, observability, load tests, backups, CI and deployment. A separate GPU inference host can serve the model behind an authenticated gateway.

Acceptance: test deterministic behavior with demo/fake providers, then run an actual model smoke test, multi-turn context test, latency and cancellation checks on the target hardware. No live GPU/model performance claims are made by the automated suite.


## Phase 2 extension

GET /api/models discovers models from the configured trusted provider. POST /api/chat optionally accepts an installed model name; POST /api/retry accepts chat_id and an optional installed model. Retry reuses the final user context, excluding the last assistant message if present, and updates that assistant row only after successful completion. A failed retry leaves the previous response intact. The shared generation lock protects history mutations during inference. The configured model remains the default for legacy API clients.

The stream additionally emits status (text) and stats (numeric provider metrics). Thinking text is ignored; only an activity label is sent. Model discovery uses a bounded response and an 8-second socket timeout. Inference has a configurable 10–1800 second socket timeout (default 180). The browser polls backend configuration and refreshes state on reconnection. This indicator is not an Ollama health probe. Offline recovery does not restart a crashed server.

The Markdown renderer constructs allowlisted elements and text nodes only; HTML, executable code, remote resources, and links are not interpreted. It supports a limited Markdown subset, not full CommonMark, and lightweight syntax highlighting for Python/JavaScript/TypeScript/JSON. Streaming deltas are plain text until saved history is rendered. The Windows startup helper validates installed models. Existing SQLite data is compatible; historical model attribution is not stored. Immediate backend cancellation, durable jobs, authentication, file uploads, long-term memory and production deployment remain future work.

CI runs Python unit and HTTP integration tests and Node syntax/renderer tests; live Ollama inference, actual browser layout, and Windows PowerShell execution must be validated on target hardware.

## Direct Ollama Edge Execution Limits & Durable Cloud Alternative

Supabase Edge Runtime enforces a `150 s` hard wall-clock ceiling (`400 s` on Paid plans), `150 s` request idle timeout, and `2 s` CPU soft limit. Application-level NDJSON heartbeats reset proxy/HTTP idle timers and persist slot leases, **but cannot extend the Edge Function's hard wall-clock lifetime**.

To handle long-running `tfm-8b:latest` (`~5.1 tok/s` + cold-load latency) safely without isolate termination or silent partial-response loss:

1. **Separated timeouts (`supabase/functions/workspace/ollama.ts`):**
   - `OLLAMA_CONNECT_TIMEOUT_MS` (`15 s`) for model discovery;
   - `OLLAMA_COLD_START_TIMEOUT_MS` (`95 s` local / `85 s` remote) for initial `/api/chat` headers;
   - `OLLAMA_STREAM_IDLE_TIMEOUT_MS` (`45 s`) reset continuously on `message.thinking`, `message.content`, and `message.tool_calls` chunks;
   - `EDGE_MAX_EXECUTION_MS` (`132 s` default, `~18 s` inside the `150 s` Free/local wall-clock cap) so partial content flushes via `direct_complete(..., save_partial=true)` and `workspace_private.inference_slots` releases cleanly in `finally`.
2. **Low-CPU keepalive (`supabase/functions/workspace/index.ts`):**
   - NDJSON `status` keepalive events emit every `4 s`; Postgres `direct_renew_slot` / `direct_progress` checkpoints flush every `12 s` or `>= 400` chars so Edge CPU stays well beneath `2 s`.
3. **Durable worker-free options compared when reasoning requires `> 150 s` (Phase 7 evaluation):**
   - **Option 1 — Bounded Response Generation + Application Continuation (Current Active Baseline):** Enforces mode-specific token ceilings (`fast: 480`, `standard: 680`, `deep: 720` on `150 s` tier / `1280` on `400 s` tier), stops cleanly inside `132 s`, persists partial output (`token_budget_exhausted` / `edge_budget_exceeded`), and exposes deduplicated **`Continue response`** (`/api/continue`) without `think` overhead so users finish multi-step answers across requests with zero mandatory worker.
   - **Option 2 — Durable Asynchronous Execution with Resumable Output:** Submit jobs to Postgres, run an async durable orchestrator (e.g., Supabase Queues/`pgmq` + webhooked long-running worker or Edge Chaining / Postgres checkpoint loop), stream via Supabase Realtime cursor + persisted chunks, and resume UI polling without holding an Edge HTTP stream open for `> 150 s`. Preserves worker-free UX if backed by managed webhooked compute; adds queue latency vs direct streaming.
   - **Option 3 — Long-Running Serverless Backend Service (No Polling Python Worker):** Upgrade Supabase Edge to Paid (`400 s` wall-clock cap, `EDGE_MAX_EXECUTION_MS=360000`) or deploy the direct Ollama relay to **Vercel Fluid Compute (`<= 800 s`)** / **Google Cloud Run (`<= 3600 s`)**, verifying Supabase JWT via `auth.getUser`, enforcing the Postgres single-slot lease, and streaming NDJSON directly over HTTPS Basic Auth to Ollama.
   - **Option 4 — Appropriately Secured Local Inference Gateway / Optional Fallback Worker:** Keep a hardened HTTPS reverse gateway (ngrok Basic Auth or Cloudflare Tunnel mTLS) with `/api/ps` blocked, or enable the existing `ai_app/cloud_worker.py` (`execution_mode="worker"`) solely when unattended multi-minute batch queues are preferred (disabled by default; never required at runtime).
