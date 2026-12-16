# ThinkFrame AI — private ChatGPT MCP integration (Phase 1)

This isolated integration runs alongside the existing AI-app deployment. It does not change
the frontend, Supabase, database schemas, or worker. It sends only the supplied prompt to
the configured local Ollama model. It does not read history, memories, private documents
or credentials. Treat tool output as untrusted model-generated text.

## Windows setup

From the repository root, use PowerShell (Python 3.10+ and running Ollama required):

    ollama list
    python -m venv "$env:LOCALAPPDATA\ThinkFrame\mcp-venv"
    $py = "$env:LOCALAPPDATA\ThinkFrame\mcp-venv\Scripts\python.exe"
    & $py -m pip install -r integrations/chatgpt_mcp/requirements.txt
    & $py -m unittest discover -s integrations/chatgpt_mcp -p "test_*.py" -v
    $env:THINKFRAME_MCP_MODEL = "tfm-8b:latest"

Use an installed model tag if yours differs. Only one configured model is available.
Run the MCP Inspector for local protocol testing (requires Node.js and trusted npm access):

    $server = (Resolve-Path integrations/chatgpt_mcp/server.py).Path
    npx.cmd @modelcontextprotocol/inspector "$py" "$server"

Use the Inspector's local authenticated interface; do not expose it on the network.
List tools, call thinkframe_status, then ask_thinkframe with "What is 17 + 25?".
Expect a true available status and an actual local answer of 42 with measured metrics.
Stop the Inspector after testing. A standalone stdio server waits for MCP input, so
running server.py directly will not show a browser or chat interface.

## Phase 2 — private Secure MCP Tunnel

Follow the current official instructions:
- https://developers.openai.com/api/docs/guides/secure-mcp-tunnels
- https://github.com/openai/tunnel-client/blob/master/docs/onboarding.md
- https://platform.openai.com/settings/organization/tunnels

Create a dedicated private tunnel, associate it with the intended ChatGPT workspace,
and grant only the necessary Tunnels Read + Use permissions to the runtime key.
Use the supported Windows tunnel-client binary and inspect its current quickstart
and help. Configure its stdio command to launch the absolute paths to the virtual
environment Python executable and server.py above. Supply the restricted runtime
key via a local secure input/environment reference, never in git or chat. Do not
use a Platform admin key for the runtime.

Run tunnel-client doctor --profile thinkframe --explain and then
tunnel-client run --profile thinkframe after configuring that profile. Keep it
running while using ChatGPT. In ChatGPT Plugins, choose Add custom MCP server,
Connection: Tunnel, select your tunnel and create a private plugin. Workspace
permissions and tunnel permissions must both allow it. Use private workspace
access; do not publish this unauthenticated stdio tool as a public endpoint.
Confirm discovery and a real tool invocation before calling the connection complete.

## Limits and acceptance

- Loopback Ollama only; no inbound public ports or arbitrary network destinations.
- Fixed model tag, 6,000-character prompt limit, at most 512 output tokens, 120-second
  per-request HTTP deadline; one concurrent MCP generation per process.
- Existing app and MCP have separate concurrency controls; simultaneous app use can
  still contend for Ollama resources. Timeouts do not prove model cancellation.
- No prompt logging added; the local model's answer is sent back to ChatGPT, so
  do not include secrets or unauthorized private information.
- No OpenAI inference API, paid routing, database integration or automated deployment
  is enabled in this phase. Those are separate follow-up changes.
- Mocked bridge tests, actual MCP tool discovery, real Ollama generation, and
  authenticated tunnel invocation are distinct acceptance checks.


## Phase 4 — automatic inference policy (phase4-v1)

No user-facing mode selector, additional model call, cloud inference, or GPU setting
change is required. The bridge uses conservative local heuristics. Explicit depth,
format, transformation, multiline and long requests recognized by the policy retain
their original text and the previous 512-token ceiling. Other requests retain the
original prompt with a bounded response-guidance suffix.

| Profile | Maximum output tokens | Default guidance |
| --- | ---: | --- |
| arithmetic | 64 | Final answer only |
| fact | 96 | One clear sentence |
| reasoning (including math) | 384 | Essential steps once, final answer |
| programming | 384 | Complete code, essential edge cases |
| tamil | 384 | Natural Tamil when requested, correct terminology, avoid repetition |
| explanation | 384 | Self-contained concise explanation |
| user_directed / general | 512 | Preserve explicit instructions; general requests avoid filler |

These are ceilings, not target lengths. Classification is heuristic and not a
semantic guarantee. Thinking remains disabled as before. A normal Ollama stop
does not prove factual correctness. The bridge reports policy_version,
response_profile, output_token_budget and completion_status in addition to the
existing metrics. Truncated or uncertain outputs retain their actual text and
include a completion_notice. No automatic retry or invented continuation is
used: another full generation could double latency. Ask for a shorter answer or
a missing section if necessary. Existing 120-second request deadline, single
concurrent inference per MCP process, 6,000-character user prompt limit and
4,096-token context are unchanged. Long code and explanations can still hit limits.

### Local Windows validation

Use the repository that actually launches the tunnel, not another clone.
Check that there are no uncommitted changes before switching branches; do not
reset or overwrite unrelated files. Run from that repository:

    git fetch origin refs/heads/feat/thinkframe-mcp-phase4:refs/remotes/origin/feat/thinkframe-mcp-phase4
    git switch -c feat/thinkframe-mcp-phase4 --track origin/feat/thinkframe-mcp-phase4
    & .\.venv\Scripts\python.exe -m unittest discover -s integrations/chatgpt_mcp -p "test_*.py" -v

If the branch already exists locally, switch to it instead of creating it again.
Use the Python environment configured in your tunnel profile; install the existing
requirements if necessary. Run only one benchmark/inference at a time, with other
app inference and the tunnel idle. The following runs seven fixed prompts locally
and prints the actual results as JSON lines; a nonzero exit indicates an inference
error or non-complete stop, not a semantic accuracy score.

    & .\.venv\Scripts\python.exe integrations/chatgpt_mcp/benchmark_phase4.py

Restart the existing tunnel profile using the same credentials, executable and
server path. A live MCP call should return policy_version "phase4-v1". No new
credentials or plugin registration should be necessary.

### GPU investigation (read-only, local Windows)

The second pre-Phase-4 benchmark measured 406.167 s generation out of 413.973 s
bridge elapsed time (98.1%); it did not measure GPU utilization or residency.
Before forcing GPU layers or modifying context size, collect:

    ollama ps
    Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
    }

Check the PROCESSOR column of ollama ps while the model is loaded. For NVIDIA,
run the same nvidia-smi query with -l 1 in another terminal during the benchmark,
then Ctrl+C. For other GPUs, use Windows Task Manager GPU compute engine and
dedicated/shared GPU memory graphs. Do not include credentials, full process
command lines, or unrelated log content when sharing diagnostics.

Compare generation rate, elapsed time, output tokens and completion rate under
the same model, hardware and workload. If the model is partially CPU-resident,
investigate VRAM pressure and other workloads before changing model settings.
Do not assume that a shorter response is a higher tokens/s rate.
See https://docs.ollama.com/faq and https://docs.ollama.com/api/chat.

### Acceptance before merging

- Unit tests and private tunnel smoke test pass.
- All seven benchmark answers are manually checked, especially idiomatic Tamil
  and executable code; compare against the two measured pre-Phase-4 rounds.
- No new truncation on previously complete prompts; no incomplete output is
  represented as complete. Check code completeness and explicit format/depth.
- Record actual local GPU/CPU placement and observed GPU memory/compute use.
- Run additional independent prompts before accepting accuracy or latency gains.
- Rollback: stop the tunnel, switch the clean working tree back to
  fix/thinkframe-mcp-latency, and restart the existing profile. Do not merge to main
  until separately authorized.
