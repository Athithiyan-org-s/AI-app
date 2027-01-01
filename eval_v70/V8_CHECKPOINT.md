# V8 development checkpoint

The isolated branch v65-recovery starts at 34abb45. Antigravity owns the main checkout and V7 ledger. These are pre-integration observations. Never count them against a different build.

## Environment and evidence

The installed single-instance launcher targets the main checkout and port 8000. The interactive audit used headed Chromium, the real web assets and FastAPI application on loopback port 18048, a separate SQLite database, and synthetic conversations. The audit runs without the production lifespan or background warm-up. Its normal mode cannot launch a model. The V8 title tests explicitly start the title worker. No main database or PostgreSQL migration was exercised.

Local evidence and downloads are in .v65-data/audit under the isolated checkout. They are intentionally excluded from Git. Each row identifies the implementation commit for the change tested, including testing of the corresponding working files before commit.

| Implementation | Evidence | Result |
| --- | --- | --- |
| 9a24ea8 | before.png, after.png | Earlier browser probe held one search result and delivered it late. Fixed stale overwrite and SQLite punctuation error. |
| 3608173 | model policy tests | Restrict live inventory and routing to the approved Ministral pair. Other files remain untouched. |
| 6e9e31f | PDF-before.png, PDF.png, PDF-preview.png, Word.png, Excel.png, PowerPoint.png | Cold document request raised AttributeError. Direct CSV export produced PDF, DOCX, XLSX and PPTX. Downloaded all four and parsed their actual records. PDF preview opened. |
| 5542859 | context-before.png, context-after.png, edit.png, regenerate.png, reopened.png | Resolved a percentage reference to the prior scalar answer. Edited turn and regenerated version survived reload and keyboard search. |
| 5542859 | upload-before.png, upload-after.png, warehouse.xlsx | File picker accepted a real CSV. Downloaded workbook retained the header and three item counts. |
| bcdd58b | result.png, title-addition.png, title-stable.png, title-greeting.png, title-refined.png, title-renamed-reply.png | Arithmetic title became Simple Addition. Greeting refined on a substantive turn. Manual rename persisted across process restart. |
| bcdd58b | title-Instant.png through title-Extra-High.png, modes-after-reload.png | Selected five manual levels. Verified synchronized titles with local calculations. Extra High survived reload. Auto exercised separately. |
| 8944de6 | chart-before.png, chart-data.png, chart-reload.png | Checked actual signed bar positions, expanded data, reloaded the saved conversation. |
| fa94b71 | temporary-before.png, temporary-response.png | Restored mobile temporary chat at 360 px. A text-only prompt no longer imports image processing. |
| 585d410 | title-tamil.png, title-tanglish.png, title-english.png | Tamil, Tanglish and English arithmetic used local calculation and localized intent labels. |
| 5f72776 | pending-title.png, reconciled-title.png | Suppressed title worker for a turn and restarted the isolated app. Recovered one title and one existing answer without resubmission. |

The combined isolated regression run on 5f72776 passed 166 tests with four warnings. It covered eval_v70/test_recovery.py and the model_policy_v42, response_quality, v6_quality, artifact_formats, artifact_engine_v63, title_gen, structured_response and header_and_regeneration test modules. Inference failures were injected at the worker boundary. Live calculations and direct file exports use local tools. A valid title during unavailable inference does not count as a successful language-model answer.

## Resume and handoff

1. Check current branch, working files, runner, server owner and available resources. Use the existing isolated worktree and Python environment.
2. Keep model traffic off the shared server while V7 runs. Use only a verified idle window. Observe actual output quality, title suggestion latency, language handling, cancellation, refresh while streaming, and artifact revisions. Do not load or switch models in a borrowed session.
3. Verify the additive title_state column against an isolated PostgreSQL database before production use. Test cold process recovery of chat generation separately from title recovery. Existing stale generations are marked interrupted. No automatic replay after process death has been validated.
4. At an authorized integration checkpoint reconcile Antigravity changes, especially artifact formulas, model admission, vision, frontend and tests. Retest temporary image uploads with its vision changes. Recheck desktop startup, slider synchronization, title persistence, memory and project isolation, downloads, and interrupted retries. Never overwrite the V7 ledger.
5. Keep local evidence private. Record post-integration build identity and obtain the affected V7 retest results before publishing conclusions.
