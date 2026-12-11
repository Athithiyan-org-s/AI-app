# TFM Node connector — Phase B local pilot

The runtime is Node.js + TypeScript, uses a dedicated Supabase Auth account with the publishable/anon key, makes outbound HTTPS (or local loopback) requests, and never exposes Ollama to the internet. The Python worker is not required by this path; the installer uses Python only to protect existing files.

## Scope and safety

- Ordinary chat/retry (text up to 4,000 characters; image questions up to 2,000) uses a durable Node queue. Images use private `workspace-files` storage and a same-owner/same-conversation attachment snapshot. No base64 image is written to chat history.
- The new Node lane uses the existing global database inference slot; legacy Python claims exclude Node jobs. Do not run the legacy Python worker with the same provider account, and stop other standalone Ollama inference tests while the service is running.
- `TFM_NODE_WORKER_ENABLED=true` is an explicit Edge configuration switch. When absent, normal direct inference remains the default. Node models use a 90-second presence window. `service.mts check` publishes presence but does not claim jobs; start `serve` immediately afterward.
- Direct PDF tools, document indexing, summaries, Continue and larger text requests retain the existing direct path in this pilot. That path needs its own configured Ollama connection; it is not automatically migrated or enabled on hosted Supabase. For this reason, do not deploy Phase B to production yet.
- Retrieval is owner-scoped lexical search by default, honoring enabled memory and personalization settings; set `TFM_NODE_SEMANTIC=1` only if you want an extra embedding/model swap for text jobs with knowledge. No scanned PDF support or auto-start service in this phase.
- Node cold-start handling retains the Phase A 900-second application deadline, but underlying HTTP/runtime errors and hardware constraints can still interrupt requests. It does not make models load faster.
- SQL tests must pass locally before applying the migration. They are not live tests; a live test is still required. No hosted writes, Git commits, deployment, or database reset is performed by the package.

## Sequence (Windows PowerShell)

1. Extract the ZIP outside the repository, then run `apply.py --repo <repo> --backup <backup>` (dry run) and repeat with `--apply`.
2. In repo run `node --experimental-strip-types --test worker-node/connector.test.mjs worker-node/queue.test.mjs` and `node --test tests/tfm_node_db.test.mjs`; run `npm.cmd test`. Stop if any fail.
3. Use `npx.cmd supabase migration new tfm_node_connector`; copy `worker-node/phase-b.sql` into the new migration file. Check `npx.cmd supabase migration up --help`, then `npx.cmd supabase migration up --local`. Do not run `db reset` or `db push`.
4. Load local status JSON into session env: `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY` (or `ANON_KEY`), `SUPABASE_SERVICE_ROLE_KEY` (only for provisioning), `TFM_OWNER_EMAIL`, a distinct `WORKER_EMAIL` and privately entered `WORKER_PASSWORD`. Use `node --experimental-strip-types worker-node/provision.mts` to create/pair the local worker, then remove the service-role env variable. The provision command refuses non-loopback Supabase URLs and refuses to reassign existing users. Use a worker password at least 12 characters. Keep secrets out of files/chat.
5. Start service in a separate PowerShell: `node --experimental-strip-types worker-node/service.mts serve`. It validates all four Ollama models before claiming jobs. The worker credentials are session environment variables, not frontend configuration.
6. Back up `supabase/functions/.env` privately. Append or update `TFM_NODE_WORKER_ENABLED=true`. Restart `npx.cmd supabase functions serve workspace --env-file supabase/functions/.env`. Build frontend in a terminal with local URL and publishable key: `npm.cmd run build`. Refresh browser. Existing local frontend URL remains unchanged.
7. Test new text chat, fast OCR and deep image reasoning in separate chats without manual preload. Confirm Stats/model and persisted messages after reload; also test stop, retry, and isolated account permissions. Check database jobs and the Node service console. Model loading may take several minutes.

## Rollback

Disable `TFM_NODE_WORKER_ENABLED` in the local Edge env and restart the Edge server. Stop Node service (Ctrl+C), cancel outstanding Node jobs through the owner chat interface, then return to direct inference. Do not drop tables or delete migrations. The source backup created by installer can restore files if necessary; avoid overwriting subsequent edits. If a new worker account was created but pairing failed, inspect the local Studio before retrying with another email. Do not send credentials or `.env` files to ChatGPT.
