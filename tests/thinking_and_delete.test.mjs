import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { readFile, readdir } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { transformSync } from 'esbuild';
import { PGlite } from '@electric-sql/pglite';
import { vector } from '@electric-sql/pglite-pgvector';

const tsSrc = readFileSync('supabase/functions/workspace/ollama.ts', 'utf8');
const { code } = transformSync(tsSrc, { loader: 'ts', format: 'esm' });
const { isModelResident, streamOllamaChat } = await import('data:text/javascript;base64,' + Buffer.from(code, 'utf8').toString('base64'));

function makeCfg(baseUrl) {
  return {
    baseUrl,
    username: 'u',
    password: 'p',
    isLoopback: true,
    configured: true,
    chatModel: 'tfm-8b:latest',
    embedModel: 'nomic-embed-text:latest',
    embedDimensions: 768,
    numGpu: 15,
    numCtx: 2048,
    numBatch: 128,
    keepAlive: -1,
    maxConcurrent: 1,
    connectTimeoutMs: 5000,
    coldStartTimeoutMs: 5000,
    streamIdleTimeoutMs: 5000,
    embedTimeoutMs: 5000,
    maxExecutionMs: 30000,
  };
}

async function setupMigratedDb() {
  const db = new PGlite({ extensions: { vector } });
  await db.exec(`
    create role anon; create role authenticated; create role service_role;
    create schema auth; create table auth.users(id uuid primary key);
    create function auth.uid() returns uuid language sql stable as $$select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid$$;
    grant usage on schema auth to authenticated;
    create schema storage; create table storage.buckets(id text primary key,name text,public boolean,file_size_limit bigint);
    create table storage.objects(bucket_id text,name text);
    alter table storage.objects enable row level security;
    grant usage on schema storage to authenticated; grant select,insert,delete on storage.objects to authenticated;
    create function storage.foldername(text) returns text[] language sql immutable as $$select (string_to_array($1,'/'))[1:1]$$;
    create publication supabase_realtime;
  `);
  for (const file of (await readdir('supabase/migrations')).sort()) {
    await db.exec(await readFile('supabase/migrations/' + file, 'utf8'));
  }
  return db;
}

test('conversation delete preview, exclusive vs shared file protection, preservation, and idempotency', async () => {
  const db = await setupMigratedDb();
  const scalar = async (q, args = []) => Object.values((await db.query(q, args)).rows[0])[0];
  const login = async (uid) => {
    await db.exec('reset role');
    await db.query("select set_config('request.jwt.claim.sub',$1,false)", [uid]);
    await db.exec('set role authenticated');
  };

  try {
    const alice = crypto.randomUUID();
    const bob = crypto.randomUUID();
    await db.query('insert into auth.users values($1),($2)', [alice, bob]);

    await login(alice);
    const projId = await scalar("insert into public.projects(name) values('Research') returning id");
    const c1 = await scalar("insert into public.conversations(title, project_id) values('Chat One', $1) returning id", [projId]);
    const c2 = await scalar("insert into public.conversations(title, project_id) values('Chat Two', $1) returning id", [projId]);

    // 1. Exclusive attachment & artifact in C1, plus shared attachment across C1 and C2
    const attExclusive = await scalar("insert into public.attachments(name, bytes, conversation_id) values('notes.txt', 120, $1) returning id", [c1]);
    await db.query("insert into public.conversation_attachments(conversation_id, attachment_id) values($1, $2)", [c1, attExclusive]);

    const attShared = await scalar("insert into public.attachments(name, bytes, conversation_id) values('shared.pdf', 500, $1) returning id", [c1]);
    await db.query("insert into public.conversation_attachments(conversation_id, attachment_id) values($1, $2),($3, $2)", [c1, attShared, c2]);

    const artExclusive = await scalar(
      `select (direct_register_artifact($1::uuid, $2::uuid, null, 'generate_pdf', 'pdf', 'report.pdf', 'application/pdf', $3, 1024, 2, repeat('a', 64), '{}'::jsonb, 12, 18))->>'id'`,
      [crypto.randomUUID(), c1, alice + '/art-1.pdf'],
    );
    const artKeep = await scalar(
      `select (direct_register_artifact($1::uuid, $2::uuid, null, 'generate_pdf', 'pdf', 'keep.pdf', 'application/pdf', $3, 2048, 3, repeat('b', 64), '{}'::jsonb, 10, 15))->>'id'`,
      [crypto.randomUUID(), c2, alice + '/art-2.pdf'],
    );

    // Bob cannot preview or delete Alice's conversation or files
    await login(bob);
    const bobPreview = await scalar('select public.direct_conversation_delete_preview($1)', [c1]);
    assert.equal(bobPreview.exists, false);
    const bobDel = await scalar('select public.direct_delete_conversation($1, true)', [c1]);
    assert.equal(bobDel.deleted_chat, false);

    // Alice previews C1: sees 2 exclusive files (notes.txt + report.pdf) and 1 shared file (shared.pdf)
    await login(alice);
    const preview1 = await scalar('select public.direct_conversation_delete_preview($1)', [c1]);
    assert.equal(preview1.exists, true);
    assert.equal(preview1.unshared_count, 2);
    assert.equal(preview1.shared_count, 1);
    assert.equal(preview1.exclusive_artifacts.length, 1);
    assert.equal(preview1.exclusive_attachments.length, 1);
    assert.equal(preview1.shared_attachments[0].filename, 'shared.pdf');

    // Attempted delete of shared file must be blocked server-side even if ID passed directly!
    const confirmedRes = await scalar(
      'select public.direct_delete_confirmed_files($1, $2::uuid[], $3::uuid[])',
      [c1, [artExclusive], [attExclusive, attShared]],
    );
    assert.deepEqual(confirmedRes.deleted_artifact_ids, [artExclusive]);
    assert.deepEqual(confirmedRes.deleted_attachment_ids, [attExclusive]);
    assert.equal(await scalar('select count(*)::int from public.attachments where id = $1', [attShared]), 1, 'shared attachment must survive');

    // Finish deleting C1 and confirm idempotent second delete
    const delC1 = await scalar('select public.direct_delete_conversation($1, true)', [c1]);
    assert.equal(delC1.deleted_chat, true);
    assert.equal(delC1.already_deleted, false);
    const delC1Again = await scalar('select public.direct_delete_conversation($1, true)', [c1]);
    assert.equal(delC1Again.already_deleted, true);
    assert.equal(delC1Again.deleted_chat, false);

    // Active job + preservation when checkbox is UNCHECKED (delete_files = false) on C2:
    const ticket = await scalar("select public.direct_acquire_slot('chat', null, 60, 12)");
    assert.ok(ticket);
    const submitRes = await scalar("select public.direct_submit('chat', $1, 'tfm-8b:latest', 'Hello world', null, 'standard', '{}'::jsonb, null)", [c2]);
    await db.query('select public.direct_bind_slot($1, $2)', [ticket, submitRes.id]);

    const preview2 = await scalar('select public.direct_conversation_delete_preview($1)', [c2]);
    assert.equal(preview2.active_job_id, submitRes.id);

    const cancelRes = await scalar('select public.direct_cancel_conversation_jobs($1)', [c2]);
    assert.deepEqual(cancelRes.cancelled_job_ids, [submitRes.id]);
    const jobRow = (await db.query('select status from public.generation_jobs where id = $1', [submitRes.id])).rows[0];
    assert.equal(jobRow.status, 'cancelled');

    // Simulate upstream stream finally releasing the cancelling slot cleanly
    await db.query("select public.direct_release_slot($1, 'cancelled')", [ticket]);
    const slotAfterCancel = await scalar('select public.direct_slot_status()');
    assert.equal(slotAfterCancel.state, 'idle');

    const delC2Preserve = await scalar('select public.direct_delete_conversation($1, false)', [c2]);
    assert.equal(delC2Preserve.deleted_chat, true);
    assert.equal(delC2Preserve.preserved_artifacts_count, 1);
    assert.equal(delC2Preserve.preserved_attachments_count, 1);

    // Shared attachment & preserved artifact remain in Alice's library with conversation_id nulled cleanly
    const survivedArt = (await db.query('select conversation_id, filename from public.artifacts where id = $1', [artKeep])).rows[0];
    assert.equal(survivedArt.conversation_id, null);
    assert.equal(survivedArt.filename, 'keep.pdf');
    const survivedAtt = (await db.query('select conversation_id, name from public.attachments where id = $1', [attShared])).rows[0];
    assert.equal(survivedAtt.conversation_id, null);
    assert.equal(survivedAtt.name, 'shared.pdf');

    // Verify generation_jobs cascade-cleaned with conversation and slot remains free
    assert.equal(await scalar('select count(*)::int from public.generation_jobs where id = $1', [submitRes.id]), 0);
    const nextTicket = await scalar("select public.direct_acquire_slot('chat', null, 60, 12)");
    assert.ok(nextTicket, 'slot must be released when active chat is deleted');
  } finally {
    await db.close();
  }
});

test('messages.metadata persists verified thinking and timing metrics via direct_complete', async () => {
  const db = await setupMigratedDb();
  const scalar = async (q, args = []) => Object.values((await db.query(q, args)).rows[0])[0];
  try {
    const alice = crypto.randomUUID();
    await db.query('insert into auth.users values($1)', [alice]);
    await db.query("select set_config('request.jwt.claim.sub',$1,false)", [alice]);
    await db.exec('set role authenticated');

    const c = await scalar("insert into public.conversations(title) values('Metrics') returning id");
    const ticket = await scalar("select public.direct_acquire_slot('chat', null, 60, 12)");
    const job = await scalar("select public.direct_submit('chat', $1, 'tfm-8b:latest', 'Explain integration by parts', null, 'deep', '{}'::jsonb, null)", [c]);
    await db.query('select public.direct_bind_slot($1, $2)', [ticket, job.id]);

    const metrics = {
      mode: 'deep',
      model: 'tfm-8b:latest',
      think: true,
      skipped_thinking: false,
      thinking_ms: 4200,
      first_thinking_ms: 350,
      first_answer_ms: 4550,
      generation_ms: 6800,
      total_ms: 7100,
      eval_count: 142,
      eval_duration: 12000000000,
      activities: ['Analyzing the question', 'Preparing the answer'],
    };
    const msgId = await scalar(
      "select public.direct_complete($1, $2, 'Here is the proof.', $3::jsonb, true, '[]'::jsonb, null, false, '{}'::uuid[])",
      [job.id, job.lease, JSON.stringify(metrics)],
    );
    const saved = (await db.query('select metadata from public.messages where id = $1', [msgId])).rows[0];
    assert.equal(saved.metadata.thinking_ms, 4200);
    assert.equal(saved.metadata.think, true);
    assert.deepEqual(saved.metadata.activities, ['Analyzing the question', 'Preparing the answer']);
  } finally {
    await db.close();
  }
});

test('isModelResident and streamOllamaChat record real resident state and separate thinking vs answer timings', async () => {
  let psModels = [{ name: 'tfm-8b:latest' }];
  let server;
  try {
    server = http.createServer((req, res) => {
      if (req.url === '/api/ps') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ models: psModels }));
        return;
      }
      if (req.url === '/api/chat') {
        res.writeHead(200, { 'Content-Type': 'application/x-ndjson' });
        res.write(JSON.stringify({ message: { thinking: 'Checking arithmetic ' } }) + '\n');
        setTimeout(() => {
          res.write(JSON.stringify({ message: { content: '42' } }) + '\n');
          res.write(JSON.stringify({
            done: true,
            eval_count: 8,
            eval_duration: 1_000_000_000,
            total_duration: 1_250_000_000,
            prompt_eval_duration: 80_000_000,
            load_duration: 0,
          }) + '\n');
          res.end();
        }, 60);
        return;
      }
      res.writeHead(404).end();
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const port = server.address().port;

    const cfg = makeCfg(`http://127.0.0.1:${port}`);
    assert.equal(await isModelResident(cfg, 'tfm-8b:latest'), true);
    psModels = [];
    assert.equal(await isModelResident(cfg, 'tfm-8b:latest'), false);

    let thinkingFired = 0;
    let generatingFired = 0;
    const result = await streamOllamaChat(
      cfg,
      { model: 'tfm-8b:latest', messages: [{ role: 'user', content: 'hi' }], mode: 'standard', think: true },
      {
        onThinking: () => { thinkingFired++; },
        onGenerating: () => { generatingFired++; },
        onDelta: () => {},
      },
      new AbortController().signal,
    );
    assert.equal(thinkingFired, 1);
    assert.equal(generatingFired, 1);
    assert.equal(result.content, '42');
    assert.ok(result.firstThinkingMs >= 0);
    assert.ok(result.firstAnswerMs >= result.firstThinkingMs);
    assert.ok(result.thinkingMs >= 40);
    assert.ok(result.answerMs >= 0);
  } finally {
    if (server) await new Promise(resolve => server.close(resolve));
  }
});

test('Phase 01 & 02 UI contracts: thinking panel, Skip control, and modern Delete modal present without prohibited elements', async () => {
  const [html, appJs, css, clientJs] = await Promise.all([
    readFile('web/index.html', 'utf8'),
    readFile('web/app.js', 'utf8'),
    readFile('web/styles.css', 'utf8'),
    readFile('cloud/client.js', 'utf8'),
  ]);

  assert.ok(!appJs.includes('window.confirm'), 'browser window.confirm must be replaced with modern custom dialog');
  assert.ok(html.includes('id="delete-chat-dialog"'));
  assert.ok(html.includes('id="delete-chat-files"'));
  assert.ok(appJs.includes('openDeleteChatDialog'));
  assert.ok(appJs.includes('Preparing response'));
  assert.ok(appJs.includes('Thought for '));
  assert.ok(appJs.includes('Deleting chat...'));
  assert.ok(appJs.includes("Couldn't delete this chat. Please try again."));
  assert.ok(appJs.includes('thinking_effort'));
  assert.ok(css.includes('border-radius: 24px'));
  assert.ok(css.includes('var(--danger-bg)'));
  assert.ok(css.includes('var(--danger-border)'));
  assert.ok(css.includes('var(--danger-text)'));
  assert.ok(clientJs.includes('chat_delete_preview'));
  assert.ok(clientJs.includes('chat_delete'));
});
