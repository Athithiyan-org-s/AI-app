# AI App

A local-first, ChatGPT-inspired AI chat application. The frontend is intentionally dependency-free, and the Python backend owns conversation persistence, context construction, and model calls.

## Quick start (Windows PowerShell)

    git clone https://github.com/Athithiyan-org-s/AI-app.git
    cd AI-app
    git switch feat/chat-foundation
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
