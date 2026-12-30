# ThinkFrame Companion v1

A single-user local Python CLI for your existing `thinkframe-ai:8b-fast` and `thinkframe-ai:8b` Ollama models. No new model weights are bundled or downloaded. No paid LLM API is required. The companion does not train or modify either model.

## Windows setup

1. Extract the ZIP into `E:\ThinkFrame-AI`. It includes the folder `ThinkFrame-Companion-v1`.
2. Keep Ollama running. In PowerShell check `ollama list` and `py -3 --version` (Python 3.10 or newer; install from https://www.python.org/downloads/windows/ if missing).
3. Run:

```powershell
Set-Location "E:\ThinkFrame-AI\ThinkFrame-Companion-v1"
py -3 thinkframe.py
```

Or double-click `Start-ThinkFrame.cmd`. Offline mode uses only Python's standard library. For optional web search, exit the app and install the optional dependency in the same Python environment:

```powershell
py -3 -m pip install -r requirements-web.txt
py -3 thinkframe.py
```

## Try it

Type these inside the companion, not the PowerShell prompt:

```text
/remember project = ThinkFrame AI
/recall project
What is 157 * 249?
How many letters r are in strawberry?
/calc (15+3)*2
Explain neural networks in two sentences.
/mode deep
Explain binary search with an example.
/mode auto
/web Python latest stable release
/memories
/forget project
/new
/quit
```

Memory persists across sessions. To verify this, save `project`, quit, start again, and ask `What is my project?` or `/recall project`. Only facts explicitly saved using `/remember key = value` are persistent. Relevant key words may also inject saved facts into a local model request. General conversation history is in RAM only; `/new` clears it. Saving, updating or deleting a memory resets conversation context to avoid stale values. `/forget` is a logical deletion, not guaranteed forensic erasure of disk or backups.

## Routing

- Supported exact numerical expressions, simple percentage-of questions and letter counts are answered locally without calling Ollama. Fractions are shown exactly rather than rounded. This is not a general equation or proof solver.
- In auto mode, a heuristic selects the fast model (2048 context, 512 output token cap) for ordinary questions and deep model (4096 context, 1536 output token cap) for longer or reasoning-related prompts. Use `/mode fast` or `/mode deep` to override. It can misclassify. Switching models may cause a reload on a memory-constrained PC. Output caps include reasoning tokens where counted by the backend, so deep requests can be truncated; the app reports a length stop when Ollama supplies it.
- Final answer tokens stream to the terminal. Reasoning progress is indicated without printing the raw reasoning trace. Token-rate metrics are supplied by Ollama and may include reasoning tokens. A warm 8B-fast benchmark on your machine was 6.25 tokens/s; this companion has not been benchmarked on that PC.
- `/web` sends only the supplied search query to a third-party search engine using optional DDGS, then passes up to three search snippets to the local model. It does not fetch or independently validate full source pages. It lists source URLs from actual results, but model-generated citations or claims may still be incorrect. Network failure or empty results do not trigger a fabricated live answer. Regular chat is offline; time-sensitive questions receive a warning. Do not include confidential information in web queries.

## Privacy and limitations

`memory.sqlite3` is created in this folder when the app runs. It is plaintext; do not store secrets. Use Windows account permissions and disk encryption where needed. There is no multi-user authentication. The local Ollama endpoint is fixed to `127.0.0.1:11434`; redirects and proxies are disabled for model requests. The companion does not expose a network server. Search content is treated as untrusted data; prompt instructions cannot guarantee resistance to prompt injection. No arbitrary shell commands or model-generated code are executed by the companion. Model output is not a fact guarantee. Input/history budgets are character-based approximations rather than exact token counts. PDF and document retrieval, general verification, fine-tuning and web UI are not included in this phase.

## Tests

```powershell
py -3 -m unittest -v test_thinkframe
```

The included 39 tests cover exact arithmetic, explicit memory persistence, routing, streaming parsing, privacy boundaries and mocked search failures. Actual Ollama generation and live DDGS queries require your Windows PC and network; they were not executed in the development environment.

Official references: https://docs.ollama.com/api/chat ; https://docs.ollama.com/capabilities/thinking ; https://github.com/deedy5/ddgs
