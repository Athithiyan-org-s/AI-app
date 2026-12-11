# ThinkFrame AI / TFM-1.0 - Node connector foundation (Phase A)

Additive development package. No live Supabase queue consumer is enabled. Existing files, Python worker, database, auth, and deployment are unchanged.

Requires Node 22.16 or newer with native TypeScript type stripping (the project owner's Node 24.13 is suitable). No additional npm packages. The routing module is a snapshot of the supplied application's existing TypeScript reasoning classifier, with a type-only import replaced and a type inference issue fixed without changing its behavior. Share the routing module with the app in a later phase to avoid drift.

From the repository root:

    node --experimental-strip-types --test worker-node/connector.test.mjs
    node --experimental-strip-types worker-node/cli.mts check
    node --experimental-strip-types worker-node/cli.mts ask "What is 25 + 35? Reply with only the answer."
    node --experimental-strip-types worker-node/cli.mts ask "Extract all visible text." "E:\ThinkFrame-AI\vision-test.png"
    node --experimental-strip-types worker-node/cli.mts ask "Analyze the image and solve the equation." "E:\ThinkFrame-AI\vision-test.png"
    node --experimental-strip-types worker-node/cli.mts embed "ThinkFrame AI document search"

Run the smoke tests sequentially with no active browser generations. These commands contact only Ollama at http://127.0.0.1:11434. They do not register a worker or change the application. Stop with Ctrl+C if necessary. Each test reports the chosen model, response and measured timing; the connector has a bounded 900-second total inference deadline, but other network/runtime errors can occur sooner. Ollama may need to swap models. Keep OLLAMA_MAX_LOADED_MODELS=1 and OLLAMA_NUM_PARALLEL=1 in the Ollama server configuration. Serialization applies per connector instance, not across other processes. CLI images are local files with bounded size and signature checks, not authenticated Supabase uploads. The app's existing image validation remains required for any live storage access.

Files:
- connector.mts: loopback transport, automatic engine selection, streaming, cancellation, time metrics, embedding validation, serial inference, 900s deadline, 900s chat-model keep-alive.
- routing.mts: existing routing classifier snapshot.
- job-runner.mts: queue-port interface and tested lease-aware progress/heartbeat, completion and partial response behavior; no concrete database adapter yet.
- cli.mts: local smoke-test commands, no queue claims.
- connector.test.mjs: 14 automated tests using mocked Ollama and queue services.

Tests executed on Node 22.16.0. All 14 passed; strict TypeScript 5.8.3 check passed with Node type definitions. No live Windows hardware or Supabase test was performed.

Next phase: inspect the local worker RPC definitions, role policies, attachment access, job status/lease durations and idempotency. Bind the queue port to the existing authenticated worker interface, implement document and image authorization and recovery, test with separate development accounts, and only then route the frontend to the persistent Node worker. No public Ollama listener, ngrok, or service-role key in the browser is needed. Do not remove the existing Python worker or switch production until the replacement passes live tests.
