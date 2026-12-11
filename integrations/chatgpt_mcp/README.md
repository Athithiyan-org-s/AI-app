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
- Fixed model tag, 6,000-character prompt limit, 512 output tokens, 120-second
  per-request HTTP deadline; one concurrent MCP generation per process.
- Existing app and MCP have separate concurrency controls; simultaneous app use can
  still contend for Ollama resources. Timeouts do not prove model cancellation.
- No prompt logging added; the local model's answer is sent back to ChatGPT, so
  do not include secrets or unauthorized private information.
- No OpenAI inference API, paid routing, database integration or automated deployment
  is enabled in this phase. Those are separate follow-up changes.
- Mocked bridge tests, actual MCP tool discovery, real Ollama generation, and
  authenticated tunnel invocation are distinct acceptance checks.
