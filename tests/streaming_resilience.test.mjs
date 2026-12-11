import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { transformSync } from 'esbuild';
import { PGlite } from '@electric-sql/pglite';
import { vector } from '@electric-sql/pglite-pgvector';

const root = path.resolve(import.meta.dirname, '..');
const tsSrc = readFileSync(path.join(root, 'supabase/functions/workspace/ollama.ts'), 'utf8');
const { code } = transformSync(tsSrc, { loader: 'ts', format: 'esm' });
const ollamaMod = await import('data:text/javascript;base64,' + Buffer.from(code, 'utf8').toString('base64'));

function makeCfg(overrides = {}) {
  return {
    baseUrl: 'https://example-ollama.test',
    username: 'thinkframe',
    password: 'secret',
    isLoopback: false,
    configured: true,
    chatModel: 'tfm-8b:latest',
    embedModel: 'nomic-embed-text:latest',
    embedDimensions: 768,
    numGpu: 15,
    numCtx: 2048,
    numBatch: 128,
    keepAlive: -1,
    maxConcurrent: 1,
    connectTimeoutMs: 15000,
    coldStartTimeoutMs: 5000,
    streamIdleTimeoutMs: 300,
    maxExecutionMs: 5000,
    inferenceTimeoutMs: 5000,
    embedTimeoutMs: 5000,
    ...overrides,
  };
}

function makeNdjsonResponse(chunksWithDelayMs) {
  const enc = new TextEncoder();
  const body = new ReadableStream({
    async start(controller) {
      for (const item of chunksWithDelayMs) {
        if (item.delayMs) await new Promise(r => setTimeout(r, item.delayMs));
        if (item.error) {
          controller.error(item.error);
          return;
        }
        if (item.raw !== undefined) {
          controller.enqueue(enc.encode(item.raw));
        } else {
          controller.enqueue(enc.encode(JSON.stringify(item.json) + '\n'));
        }
      }
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { 'Content-Type': 'application/x-ndjson' } });
}

test('resolveModeConfig enforces bounded Fast, Standard, and Deep token budgets matching Edge ceilings', () => {
  const fast = ollamaMod.resolveModeConfig('fast', 132000);
  const std = ollamaMod.resolveModeConfig('standard', 132000);
  const deepFree = ollamaMod.resolveModeConfig('deep', 132000);
  const deepPaid = ollamaMod.resolveModeConfig('deep', 360000);

  assert.equal(fast.think, false);
  assert.equal(fast.numPredict, 480);
  assert.equal(std.think, true);
  assert.equal(std.numPredict, 680);
  assert.equal(deepFree.think, true);
  assert.equal(deepFree.numPredict, 720);
  assert.equal(deepPaid.numPredict, 1280);
});

test('streamOllamaChat treats thinking chunks as active inference resetting streamIdleTimeoutMs', async () => {
  const origFetch = globalThis.fetch;
  let thinkingCount = 0;
  let generatingCount = 0;
  let delta = '';
  let stats = null;

  globalThis.fetch = async () => makeNdjsonResponse([
    { delayMs: 100, json: { message: { role: 'assistant', thinking: 'Step 1...' }, done: false } },
    { delayMs: 120, json: { message: { role: 'assistant', thinking: 'Step 2...' }, done: false } },
    { delayMs: 120, json: { message: { role: 'assistant', thinking: 'Step 3...' }, done: false } },
    { delayMs: 120, json: { message: { role: 'assistant', thinking: 'Step 4...' }, done: false } },
    { delayMs: 60, json: { message: { role: 'assistant', content: 'Final ' }, done: false } },
    { delayMs: 40, json: { message: { role: 'assistant', content: 'Answer.' }, done: false } },
    { delayMs: 10, json: { done: true, eval_count: 42, eval_duration: 500000000, total_duration: 600000000, load_duration: 2000000 } },
  ]);

  try {
    // Notice total thinking time (~460ms) exceeds streamIdleTimeoutMs (220ms), yet succeeds cleanly!
    const cfg = makeCfg({ streamIdleTimeoutMs: 220, maxExecutionMs: 4000 });
    const ac = new AbortController();
    const res = await ollamaMod.streamOllamaChat(
      cfg,
      { model: 'tfm-8b:latest', messages: [{ role: 'user', content: 'Hi' }], mode: 'deep' },
      {
        onThinking: () => { thinkingCount++; },
        onGenerating: () => { generatingCount++; },
        onDelta: t => { delta += t; },
        onStats: s => { stats = s; },
      },
      ac.signal,
    );
    assert.equal(thinkingCount, 1);
    assert.equal(generatingCount, 1);
    assert.equal(delta, 'Final Answer.');
    assert.equal(res.content, 'Final Answer.');
    assert.equal(res.thinkingChars, 36);
    assert.equal(stats.eval_count, 42);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamOllamaChat triggers stream_idle_timeout and preserves partial content on prolonged stall', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => {
    const enc = new TextEncoder();
    const body = new ReadableStream({
      start(controller) {
        controller.enqueue(enc.encode(JSON.stringify({ message: { content: 'Partial start ' }, done: false }) + '\n'));
        init.signal.addEventListener('abort', () => {
          try { controller.error(new DOMException('Aborted', 'AbortError')); } catch {}
        }, { once: true });
      },
    });
    return new Response(body, { status: 200 });
  };

  try {
    const cfg = makeCfg({ streamIdleTimeoutMs: 150, maxExecutionMs: 3000 });
    await assert.rejects(
      ollamaMod.streamOllamaChat(
        cfg,
        { model: 'tfm-8b:latest', messages: [{ role: 'user', content: 'Test' }], mode: 'standard' },
        { onDelta: () => {} },
        new AbortController().signal,
      ),
      err => err.code === 'timeout' && err.partialContent === 'Partial start ' && /inactive|paused/i.test(err.message),
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamOllamaChat stops cleanly at maxExecutionMs Edge budget and preserves partial response', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => {
    const enc = new TextEncoder();
    const body = new ReadableStream({
      start(controller) {
        controller.enqueue(enc.encode(JSON.stringify({ message: { content: 'Part A ' }, done: false }) + '\n'));
        const iv = setInterval(() => {
          try {
            controller.enqueue(enc.encode(JSON.stringify({ message: { thinking: '.' }, done: false }) + '\n'));
          } catch {}
        }, 40);
        init.signal.addEventListener('abort', () => {
          clearInterval(iv);
          try { controller.error(new DOMException('Aborted', 'AbortError')); } catch {}
        }, { once: true });
      },
    });
    return new Response(body, { status: 200 });
  };

  try {
    const cfg = makeCfg({ streamIdleTimeoutMs: 1000, maxExecutionMs: 200 });
    await assert.rejects(
      ollamaMod.streamOllamaChat(
        cfg,
        { model: 'tfm-8b:latest', messages: [{ role: 'user', content: 'Deep' }], mode: 'deep' },
        { onDelta: () => {} },
        new AbortController().signal,
      ),
      err => err.code === 'timeout' && err.partialContent === 'Part A ' && /Edge Function/i.test(err.message),
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamOllamaChat classifies mid-stream TCP close distinctly as stream_interrupted (not tunnel_offline) and preserves partial text', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => makeNdjsonResponse([
    { delayMs: 10, json: { message: { content: 'Partial before disconnect' }, done: false } },
    { delayMs: 10, error: new TypeError('network connection lost') },
  ]);

  try {
    const cfg = makeCfg();
    await assert.rejects(
      ollamaMod.streamOllamaChat(
        cfg,
        { model: 'tfm-8b:latest', messages: [{ role: 'user', content: 'Hi' }], mode: 'standard' },
        { onDelta: () => {} },
        new AbortController().signal,
      ),
      err => err.code === 'stream_interrupted' && err.partialContent === 'Partial before disconnect',
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamOllamaChat triggers cold_start_timeout when headers stall during model loading', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => {
    return await new Promise((_, reject) => {
      init.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
    });
  };

  try {
    const cfg = makeCfg({ coldStartTimeoutMs: 120, maxExecutionMs: 2000 });
    await assert.rejects(
      ollamaMod.streamOllamaChat(
        cfg,
        { model: 'tfm-8b:latest', messages: [{ role: 'user', content: 'Hi' }], mode: 'fast' },
        { onDelta: () => {} },
        new AbortController().signal,
      ),
      err => err.code === 'timeout' && /cold start|warm-up/i.test(err.message),
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('PostgreSQL idempotent retries, partial answer preservation, and slot release hold end-to-end', async () => {
  const db = new PGlite({ extensions: { vector } });
  try {
    await db.exec(`create role anon; create role authenticated; create role service_role;
      create schema if not exists extensions; grant usage on schema extensions to authenticated;
      create schema auth; create table auth.users(id uuid primary key);
      create function auth.uid() returns uuid language sql stable as $$select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid$$;
      grant usage on schema auth to authenticated;
      create schema storage; create table storage.buckets(id text primary key,name text,public boolean,file_size_limit bigint);
      create table storage.objects(bucket_id text,name text);
      alter table storage.objects enable row level security;
      grant usage on schema storage to authenticated; grant select,insert,delete on storage.objects to authenticated;
      create function storage.foldername(text) returns text[] language sql immutable as $$select (string_to_array($1,'/'))[1:1]$$;
      create publication supabase_realtime;`);

    for (const file of (await readdir(path.join(root, 'supabase/migrations'))).sort()) {
      await db.exec(await readFile(path.join(root, 'supabase/migrations', file), 'utf8'));
    }

    const alice = crypto.randomUUID();
    await db.query('insert into auth.users values($1)', [alice]);
    await db.query("select set_config('request.jwt.claim.sub',$1,false)", [alice]);
    await db.exec('set role authenticated');
    const scalar = async (q, args = []) => Object.values((await db.query(q, args)).rows[0])[0];

    const chat = await scalar("insert into conversations(title) values('Resilience') returning id");
    const idem = crypto.randomUUID();

    // 1. Submit with idempotency key and verify duplicate submit rejects cleanly without duplicate user message.
    const t1 = await scalar("select direct_acquire_slot('chat', null, 30, 12)");
    const j1 = await scalar("select direct_submit('chat', $1, 'tfm-8b:latest', 'First question', null, 'deep', '{}'::jsonb, $2)", [chat, idem]);
    await assert.rejects(
      db.query("select direct_submit('chat', $1, 'tfm-8b:latest', 'First question', null, 'deep', '{}'::jsonb, $2)", [chat, idem]),
      /Duplicate request/,
    );
    assert.equal(await scalar("select count(*)::int from public.messages where conversation_id=$1 and role='user'", [chat]), 1);

    // 2. Partial interruption saves partial assistant message cleanly and releases slot.
    await db.query("select direct_complete($1, $2, 'Partial output before timeout', '{\"interrupted\":true}'::jsonb, false, '[]'::jsonb, 'timeout', true)", [
      j1.id, j1.lease,
    ]);
    await db.query('select direct_release_slot($1)', [t1]);
    assert.equal(await scalar("select count(*)::int from public.messages where conversation_id=$1", [chat]), 2);

    // 3. Safe retry updates partial assistant message via message_revisions without duplicating user message.
    const t2 = await scalar("select direct_acquire_slot('retry', null, 30, 12)");
    assert.ok(t2);
    const j2 = await scalar("select direct_submit('retry', $1, 'tfm-8b:latest', null, null, 'standard', '{}'::jsonb, $2)", [chat, crypto.randomUUID()]);
    await db.query("select direct_complete($1, $2, 'Complete retried answer', '{}'::jsonb, true)", [j2.id, j2.lease]);
    await db.query('select direct_release_slot($1)', [t2]);

    assert.equal(await scalar("select count(*)::int from public.messages where conversation_id=$1 and role='user'", [chat]), 1);
    assert.equal(await scalar("select count(*)::int from public.messages where conversation_id=$1 and role='assistant'", [chat]), 1);
    assert.equal(await scalar("select content from public.messages where conversation_id=$1 and role='assistant'", [chat]), 'Complete retried answer');
    assert.equal(await scalar("select content from public.message_revisions limit 1"), 'Partial output before timeout');

    // 4. Cancel-unwind state prevents premature slot acquisition overlap and continue submits non-duplicatively.
    const t3 = await scalar("select direct_acquire_slot('chat', null, 30, 12)");
    const j3 = await scalar("select direct_submit('chat', $1, 'tfm-8b:latest', 'Second question', null, 'standard', '{}'::jsonb)", [chat]);
    await db.query('select direct_bind_slot($1, $2)', [t3, j3.id]);
    await db.query('select workspace_cancel($1)', [j3.id]);
    const stAfterCancel = await scalar('select direct_slot_status()');
    assert.equal(stAfterCancel.state, 'cancelling');
    assert.equal(await scalar("select direct_acquire_slot('retry', null, 30, 12)"), null, 'must keep slot held while upstream unwinds');
    await db.query("select direct_release_slot($1, 'cancelled')", [t3]);
    assert.equal((await scalar('select direct_slot_status()')).state, 'idle');

    // Simulate a separate running job hitting token_budget_exhausted, then direct_submit('continue') + completion.
    const t4a = await scalar("select direct_acquire_slot('chat', null, 30, 12)");
    const j4a = await scalar("select direct_submit('chat', $1, 'tfm-8b:latest', 'Long table prompt', null, 'standard', '{}'::jsonb)", [chat]);
    await db.query("select direct_complete($1, $2, 'Row 1 partial | ', '{\"done_reason\":\"length\",\"truncated\":true}'::jsonb, false, '[]'::jsonb, 'token_budget_exhausted', true, '{}'::uuid[], 'token_budget_exhausted', 'length')", [
      j4a.id, j4a.lease,
    ]);
    await db.query("select direct_release_slot($1, 'token_budget_exhausted')", [t4a]);

    const t4 = await scalar("select direct_acquire_slot('continue', null, 30, 12)");
    const j4 = await scalar("select direct_submit('continue', $1, 'tfm-8b:latest', null, null, 'standard', '{}'::jsonb)", [chat]);
    assert.equal(j4.partial_target, 'Row 1 partial | ');
    await db.query("select direct_complete($1, $2, 'Row 1 partial | Row 2 complete', '{}'::jsonb, true, '[]'::jsonb, null, false, '{}'::uuid[], 'completed', 'stop')", [j4.id, j4.lease]);
    await db.query("select direct_release_slot($1, 'completed')", [t4]);
    assert.equal(await scalar("select count(*)::int from public.messages where conversation_id=$1 and role='user'", [chat]), 3);
  } finally {
    await db.close();
  }
});

test('streamOllamaChat flags done_reason=length as token_budget_exhausted and mergeContinuationText deduplicates overlaps', async () => {
  const merged = ollamaMod.mergeContinuationText(
    '## Summary\n| Item | Rate |\n| --- | --- |\n| Machine-hour',
    '| Machine-hour | 5 products |',
  );
  assert.equal(merged, '## Summary\n| Item | Rate |\n| --- | --- |\n| Machine-hour | 5 products |');

  const msgs = ollamaMod.buildContinueMessages(
    'You are ThinkFrame AI.',
    null,
    [{ role: 'user', content: 'Explain fractions' }],
    'Step 1: Divide 240 by 48',
    2048,
  );
  assert.equal(msgs.length, 4);
  assert.equal(msgs[2].role, 'assistant');
  assert.ok(msgs[3].content.includes('without repeating'));

  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => makeNdjsonResponse([
    { delayMs: 10, json: { message: { role: 'assistant', thinking: 'Computing...' }, done: false } },
    { delayMs: 10, json: { message: { role: 'assistant', content: 'Partial table row | ' }, done: false } },
    { delayMs: 10, json: { done: true, done_reason: 'length', eval_count: 680, eval_duration: 1200000000 } },
  ]);
  try {
    const cfg = makeCfg();
    const res = await ollamaMod.streamOllamaChat(
      cfg,
      { model: 'tfm-8b:latest', messages: [{ role: 'user', content: 'Table' }], mode: 'standard' },
      { onDelta: () => {} },
      new AbortController().signal,
    );
    assert.equal(res.doneReason, 'length');
    assert.equal(res.truncated, true);
    assert.equal(res.terminationReason, 'token_budget_exhausted');
    assert.equal(res.content, 'Partial table row | ');
    assert.equal(res.stats.done_reason, 'length');
  } finally {
    globalThis.fetch = origFetch;
  }
});
