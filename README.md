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
