# AI App

The cloud workspace uses Supabase Auth, PostgreSQL, Storage, Edge Functions and Realtime. A paired Python worker makes outbound requests and runs Ollama on your computer. The original SQLite workspace remains available for offline use and migration.

## Start an isolated development workspace

Use Node 22+, Python 3.10+, Docker and Ollama. In a checkout of `feat/supabase-backend`, run:

    npm ci
    npx supabase start
    npx supabase functions serve workspace

The CLI applies the migrations to its local database. Use the URL and **publishable** key from `npx supabase status`. In a second PowerShell window:

    $env:SUPABASE_URL = 'http://127.0.0.1:54321'
    $env:SUPABASE_PUBLISHABLE_KEY = '<local publishable key>'
    npm run build
    python -m http.server 5173 --bind 127.0.0.1 --directory dist

Open http://localhost:5173, register and confirm the email using the local mail viewer reported by the CLI. The local stack uses email confirmation. For hosted environments, configure the application URL, recovery redirect and email delivery in Auth. Set `GOOGLE_AUTH_ENABLED=true` at build time only after configuring the Google provider and callback URLs.

## Pair an inference worker

Create a separate confirmed Auth account for the worker. In the **development** SQL editor, substitute the two actual Auth UUIDs and run this once per worker:

    insert into public.model_providers(owner_id,worker_uid)
    values ('<workspace owner UUID>', '<worker account UUID>');

On the worker machine set `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `WORKER_EMAIL` and `WORKER_PASSWORD` in its process environment. Store the worker password in the host secret store. The frontend build reads only the URL, publishable key and Google flag. Run:

    python -m pip install -r requirements-worker.txt
    ollama pull smollm2:135m
    ollama pull nomic-embed-text
    python -m ai_app.cloud_worker

`OLLAMA_BASE_URL` defaults to http://127.0.0.1:11434. `EMBEDDING_MODEL` defaults to `nomic-embed-text:latest` and must produce 768-dimensional vectors. Pin a model tag for repeatable indexing. Run the worker alongside your own installed chat model for normal use. Settings includes the document library, memories, projects, profile and usage. Use a separate Supabase project, frontend build and worker account for each environment. Production provisioning, migration and deployment are manual release decisions.

## Import legacy conversations

Use an explicitly chosen **confirmed owner UUID**. The exporter backs up the live SQLite file through SQLite's backup API and writes a private import package in a new directory. Keep the package outside the repository.

    python scripts/migrate_sqlite.py path/to/chat.sqlite3 path/to/private-export --owner OWNER_UUID

Optional `--pins pins.json` accepts the JSON array stored under `ai-app-pins` in the original browser. Forked conversations survive as independent conversations. The SQLite schema has no historical text for overwritten answers or source-to-fork pointers. Those details cannot be reconstructed.

Review counts and obtain the owner's explicit approval for the destination before transferring private conversations to any hosted database. On an approved destination, run `psql -X -v ON_ERROR_STOP=1 -f import.sql` using the target admin connection from your environment. The transaction validates every imported row before committing. Repeating an identical import uses stable owner-scoped IDs. If you need to reverse it, inspect the target and run the matching `rollback.sql` with the same psql options. It checks for changed rows and dependent activity before deleting the imported conversations. Keep the original SQLite database and backup.

## Verification

    python -m pip install -r requirements-worker.txt
    python -m unittest discover -s tests
    npm test
    npm run build

The isolated database suite uses PostgreSQL compiled to WebAssembly with pgvector and emulates the Supabase Auth and Storage schema interfaces. The separate `Supabase migration acceptance` workflow starts the actual CLI stack and Ollama in disposable containers. Its two user accounts and worker account are created only on loopback. No deployment credentials are required.

## Original offline SQLite workspace

    git clone https://github.com/Athithiyan-org-s/AI-app.git
    cd AI-app
    ollama pull gpt-oss:20b
    python -m ai_app.server

Open http://127.0.0.1:8000. Python 3.10+ is required. Ollama must be running and the selected model must fit your hardware. If necessary, use a smaller installed model:

    $env:AI_APP_MODEL = "llama3.2:3b"
    python -m ai_app.server

For UI testing without an installed model, explicitly enable demo mode:

    $env:AI_APP_PROVIDER = "demo"
    python -m ai_app.server

Demo mode returns a labeled fixed response, not model output. To return to Ollama, remove the environment variable or set it to ollama.

## Configuration

| Variable | Default |
| --- | --- |
| AI_APP_PROVIDER | ollama |
| AI_APP_MODEL | gpt-oss:20b |
| OLLAMA_BASE_URL | http://127.0.0.1:11434 |
| AI_APP_DB | data/chat.sqlite3 |
| AI_APP_PORT | 8000 |

No API key is required for the local Ollama provider. Only set OLLAMA_BASE_URL to an inference server you trust: chat context is sent to it. The application binds to loopback only; it is NOT designed for exposure on a public server or for multiple users. Do not publish it through a reverse proxy or tunnel until authentication, authorization, quotas and hardened hosting are implemented.

## Included

- Responsive chat interface, searchable history, new/rename/delete conversations, dark/light appearance.
- Incremental answer streaming, stop viewing a response, copy text.
- SQLite chat history and server-built bounded context.
- Ollama adapter and explicit offline demo adapter.
- Input bounds, localhost Host/Origin checks, one generation at a time, plain-text output.
- Python unit and HTTP integration test suite.

## Test

    python -m unittest discover -s tests -v

See docs/architecture.md for interfaces, limitations, and milestones. The live model integration requires your own running Ollama instance; demo and simulated-provider tests do not establish actual model quality or GPU compatibility.


## Phase 2: advanced chat

Start on Windows from the repository root with:

    .\Start-AIApp.ps1

The script prefers thinkframe-ai:8b-fast when installed and otherwise selects a configured or installed model. Use -Model "qwen3:4b" to choose a specific model, -Demo for the offline demo, or -InferenceTimeout 300 for a longer model read timeout. You may also continue launching Python directly. The browser discovers installed models and lets you switch before a turn; it remembers the selection locally. If Ollama is unavailable, start it and use the refresh-models button.

- Safe Markdown subset, code blocks with lightweight highlighting, code copy, and basic tables.
- Backend reachability indicator and automatic polling; model discovery remains a separate check.
- Elapsed generation status, final token count and speed when reported by Ollama.
- Retry/regenerate without duplicating the last user message; the previous successful answer remains until the replacement completes.
- Distinct inference and history-refresh errors. No raw model reasoning is exposed.
- AI_APP_INFERENCE_TIMEOUT defaults to 180 seconds (10–1800), per blocking provider read/connection, not a guaranteed total deadline.

Run the Python tests as above and the JavaScript tests with:

    node --check web/app.js
    node --check web/markdown.js
    node --test tests/markdown.test.js

Stop aborts the browser stream; immediate backend or model cancellation is not guaranteed. Model selection is per request, and model provenance is not yet stored with historical messages. This remains a localhost single-user application.
