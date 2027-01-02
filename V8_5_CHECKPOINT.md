# ThinkFrame AI V8.5 stabilization register

Baseline d37937d on main (V8.4.1), including f2ee62f and a007347. Preserve the local V8_4_CHECKPOINT.md and evaluation output. No release sign-off. Each open entry needs a verified cause, a failing regression before correction, a passing rerun and an application journey. Unknown causes and pending tests below remain open. No owner migration authorized by an inferred title.

## Architectural boundaries and defect register

| Reproduction | Current owner | Cause and correction | Regression and application evidence | Status |
|---|---|---|---|---|
| Select an older chat, switch twice, reload during loading. Check not found, unintended new chat, dashboard flash, missing messages/history and duplicate chat | web/app.js selection and api.py retrieval | f2ee62f addresses transient retrieval and stale list. Verify stale responses cannot win | browser rapid navigation and reload pending | open |
| Send, stop, retry, regenerate, refresh mid-continuation. Check duplicate assistant and interrupted recovery | GenerationQueue, GenerationState, recovery.py and desktop_host | Check lifecycle ownership and replay sequence at each transition | test_composer_sync, test_checkpoint_resume, test_header_and_regeneration passed earlier, repeat on current HEAD | open |
| Collapse desktop, open mobile drawer, return and refresh. Check resizing, spacing and scroll-to-bottom | web/app.js syncSidebar and styles.css | Desktop toggle omitted sync and mobile cleared saved state. Shared sync and desktop preference already in current baseline | Edge 1280/390 before lost collapse and stale aria, after retained collapse. Resize, scroll and spacing still need coverage | partial |
| First turn then rename during title generation. Check slow and incorrect titles | title_gen and chat_title | inspect queue timing and conditional update | pending live race | open |
| Request standalone draft then edit. Check empty block, broken Markdown, incorrect prompt generation, Tamil routing and unexpected file output | router, task_planner, artifact_intent and response_quality | verify separation of intent and presentation | pending bilingual multi-turn tests | open |
| Long unified specification, incompatible resident model, exhaustion, slow thinking, buffered answer | model_policy, inference, context_manager, section_engine | a007347 addresses routing and budget. Strict output validation buffers code. Verify timing and completion | 64-token report_scores probe on earlier build returned 5 asserts twice for 3 requested. 1c90b83 exact vs minimum validator passed 40 tests. Subsequent Instant format mismatch 53.62s | open |
| Evaluation creation, direct lookup and history with internal flag, memory, project, search, library and retrieval | api.py, database.py, eval clients | V8.4.1 accepts client flags as authority. Legacy SQLite migration guesses from titles | add negative scope and migration regressions and verify isolated data | open |
| Generate PDF, preview, navigate and download. Repeat other file formats | artifact_engine, artifact_pipeline, artifact_formats, web/app.js | desktop rendering and file ownership need verification | earlier format regressions passed, native verification pending | open |
| Execute permitted plugin then deny permission and retry in second account | plugins_manager, connectors, account_api | audit execution and credential boundaries | previous account probes only, full execution pending | open |

## Evaluation and hardware

V8.4 inventory lists nine categories including disabled assets. Do not assume ten runnable models or enable inactive assets. Audit local metadata before benchmarking. No new 100/1000/5000/10000 stage accepted. Prior ASGI burst measurements in V8.3_MASTER_CHECKPOINT.md are not sustained inference results. Use isolated data, authorized scope, memory headroom and the approved local worker. No production resets.

Next task is to reproduce unauthorized evaluation access in a disposable test database and centralize scope enforcement. Then verify artifact links, memory, generation recovery, browser journeys, model inventory and staged evaluations.

## Evaluation scope batch against d37937d

Reproduced two failing tests for unprivileged creation (200) and TF-personal project becoming benchmark. Separately reproduced backup failure after classification was committed. Added request-scoped EvaluationScope, denied unauthenticated internal flags, disallowed classification into personal projects, removed automatic title guessing and made migration dry-run by default. Backup now flushes inside the transaction. No personal migration run. Existing records need confirmed provenance before any --apply. Three eval clients send an unredirected X-ThinkFrame-Evaluation header only to loopback chat endpoints. Set the same private randomly generated THINKFRAME_EVAL_TOKEN (at least 32 characters) in server and evaluator environments. No token defaults. Keep out of logs and repository.

107 tests passed with 4 warnings across eval isolation, checkpoint resume, composer, header/regeneration, sidebar, model policy, V8.2 and Python counts. Matching live backend f0c3be8b26973fbdf3a771f7, personal list 200 and unprivileged internal list, search and direct lookup all 403. No permission inferred from query flags. Verify semantic retrieval, recommendations, image paths and generation visibility separately before full sign-off.

### Local registry evidence

Read headers and sizes, no load or promotion. All five GGUF files have chat templates and metadata context 262144. This is not a tested usable context. Language accuracy, tool and artifact compatibility, measured RAM, VRAM and sustained speed remain pending for each eligible route.

| Role | Architecture and bytes | Intended task and admission |
|---|---|---|
| ministral-instruct | mistral3 2146497824 | approved instant chat |
| ministral-reasoning | mistral3 2146496256 | approved thinking |
| qwen3-instruct | qwen3 2497281120 | inactive general |
| qwen3-thinking | qwen3 2497281152 | inactive reasoning |
| qwen3-coder-30b | qwen3moe 11788590240 | inactive coding |
| vision | mmproj-F16.gguf 840296608 | image projection, paired component |
| voice | model.bin 75538270 | transcription |
| embeddings | model.safetensors 90868376 and alternate formats | semantic search |
| diffusion | v1-5-pruned-emaonly.safetensors 4265146304 | illustration |

No tenth independent model identified under the configured model root. Next verify the desktop/mobile sidebar regression and scope generation events and runtime resources. No stage counts inferred from automated tests.

## Follow-up from 2228f2a

Reproduced private status exposing an internal request ID and direct image URL returning 200 for hidden evaluation data. Queue captures scope on admission, filters status/replay, separates terminal state and retains global has_work for worker shutdown and model residency. Shared visible image query now checks scope for list, library and PNG download. No change to owner content. Tests cover two active scopes, cancellation denial, replay denial, terminal state and byte-exact image downloads. 108 backend regressions passed before image change. 19 relevant tests passed afterwards. Edge sidebar test passed on live application at desktop 1280 and mobile viewport 390, including search focus, Escape, collapse, reload and keyboard expansion. Independent ASGI account probe on local PostgreSQL thinkframe_benchmark passed isolation, revocation and two simultaneous persisted calculations. Distinct accounts 1/2/3/5 history p95 ms 7.8/10.6/57.4/69.5. These are short bursts. No sustained inference capacity established.

Next verify scoped generation end-to-end in isolated PostgreSQL, response quality, recovery and staged evaluation. No native desktop acceptance inferred from Edge.

## Search and write scope follow-up from 5c5c042

Reproduced hidden full-text hits exhausting a short personal page and a scoped client creating personal chats without classification. Filter at SQL ranking time for PostgreSQL and SQLite, require explicit internal selection, and prevent an evaluation request from writing into a personal conversation. 12 isolation and sidebar tests passed. Isolated PostgreSQL ASGI evaluation with fresh benchmark schema ran verified deterministic arithmetic across all four effort settings, rejected all four duplicate submissions (409), persisted exactly eight messages, hid evaluation text from personal full-text search, found it under authorized evaluation search, and left personal memories, projects and library empty. No model performance inferred.
