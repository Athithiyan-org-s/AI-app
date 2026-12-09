# AI App architecture

## Supabase workspace

The bundled browser client signs in with Supabase Auth. Normal reads use the signed-in user’s JWT and table-level grants. The Edge function verifies the JWT with Auth, forwards it to owner-scoped RPCs and returns short-lived request results. Python serves no cloud HTTP endpoints.

PostgreSQL stores the user turn and its generation job in a single transaction. A provider belongs to one owner and one separately provisioned worker identity. Workers claim rows using `FOR UPDATE SKIP LOCKED`. Each claim has an attempt number, an expiring lease and a random ticket. Every event and completion checks the worker, ticket, state and deadline under a row lock. Cancellation invalidates the ticket. Recovery can repeat local computation after interruption, while fenced completion prevents duplicate persisted replies. The supervisor terminates the inference process on cancellation, lease loss or the five-minute deadline. Workers use the installed model name and save Ollama timing and token counters when supplied.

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
