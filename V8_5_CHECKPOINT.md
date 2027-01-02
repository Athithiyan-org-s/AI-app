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

## V8.5.1 continuation investigation from f807fcf

Real HTTP temporary Python task forced to 64 initial tokens, report_scores with three executable assertions. Four matching request streams each had one follow-up, one parsable function, three asserts and stop. Instant/Medium/High/Extra High total seconds 38.71/31.49/19.44/27.49, TTFT 38.70/31.49/19.42/27.49, reported t/s 19.36/20.09/17.85/18.24. Static AST only. Strict code buffering is still visible. A conservative fit pass trims only surplus standalone literal test examples in one valid block. Minimum counts remain unchanged. Evaluation scorer now reuses the authoritative numeric check. Four false grades reproduced before correction, including decimal and zero.

First-pass missing sections and explicit truncation plus stop reproduced eight failures. Added backend continuation reasons on every pass, a deadline gate, bounded rejected segment retry, and server manual eligibility from persisted status. UI honors saved eligibility over stale local state and verifies selected conversation after reconnect. Tests verify no context fallback remains visibly truncated, manual targeted resume, cancellation, request/row stability, replay and refresh contracts. Human cancellation never starts an automatic pass.

Live 64-token three-section backup explanation on 90c8199b3d25856a0116c56a exposed restarted numbering on Instant and excess numbering on High. Medium and Extra High produced three numbered items. Test fixtures reproduced prefix publication of restarted outlines and miscounting substeps. Trace also showed inline section labels were parsed as source data. Check headings before progressive and final acceptance and preserve quoted sources. Corrected build d88c54c35e0bbaf5cf80c4a0. 176 Python tests passed with 4 warnings, 9 JavaScript tests passed. Manual fallback still required if recovery runs out. Real socket disconnect, restart and sustained live evaluation remain open.

## V8.5.1 verification after 028c946

On d88c54c35e0bbaf5cf80c4a0 Instant skipped section 2 and Extra High stopped before 3. Added ordered heading checks, recovery of unseen sections from a restarted draft and Markdown label support. On ae78b9632a8bdbdbaed5ad43 Instant still stopped after a valid paragraph and rejected continuation. Checkpoint that progress and allow a bounded retry from it. On 5e0244ae80596e7539330627 raw output revealed a heading repeated immediately after a split word. Added a regression and narrow rewind only for an exact heading restart after a single orphaned fragment. Replayed text and reloaded row must match.

Final outline run against ecbca05798fcd56093d28004 on 127.0.0.1:8000 used temporary HTTP requests, initial_token_limit=64, three headings for storage, verification and restore. Instant / Medium / High / Extra High each used one automatic continuation and one request ID. All returned stop, truncated false and exactly one occurrence of each heading in order. TTFT seconds 2.11/24.67/0.58/0.45, total seconds 20.21/40.09/17.75/24.24, final pass t/s 9.93/8.31/7.93/7.72. Simple sentence split counts per section 2-3-2 / 2-2-2 / 2-1-2 / 2-1-2. Count adherence needs separate validation. No per-model certification from mode labels.

191 Python tests passed, 4 warnings, including artifacts, response integrity, continuation, recovery, evaluation isolation, model policy and composer. 9 JS tests passed. Detached response iterator with held worker and replay through follow_generation reconciled one assistant row with no resubmit. This exercises application code with a controlled worker, not network loss on a physical device. Prior real live tests used the local model. Next target per-section constraints and safe staged evaluation. All broader unverified V8.5 items remain open.
