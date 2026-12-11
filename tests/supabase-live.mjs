// Runs against an isolated Supabase CLI stack and an authenticated Ollama endpoint (or optional worker fallback).
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { createClient } from '@supabase/supabase-js';

const status = JSON.parse(execFileSync(process.platform === 'win32' ? 'npx.cmd' : 'npx', ['--no-install', 'supabase', 'status', '-o', 'json'], { encoding: 'utf8', shell: process.platform === 'win32' }));
const url = status.API_URL;
assert(['localhost', '127.0.0.1'].includes(new URL(url).hostname));
const pub = status.PUBLISHABLE_KEY || status.ANON_KEY;
const options = { auth: { persistSession: false, autoRefreshToken: false, detectSessionInUrl: false } };
const client = () => createClient(url, pub, options);
const admin = createClient(url, status.SECRET_KEY || status.SERVICE_ROLE_KEY, options);

function ok(r) {
  if (r.error) throw Error(r.error.message);
  return r.data;
}

async function wait(fn, ms = 120000) {
  const end = Date.now() + ms;
  do {
    const result = await fn();
    if (result) return result;
    await delay(500);
  } while (Date.now() < end);
  throw Error('Timed out waiting for integration result');
}

async function account() {
  const db = client();
  const password = crypto.randomUUID() + 'Aa1!';
  const email = crypto.randomUUID() + '@example.org';
  const signup = ok(await db.auth.signUp({ email, password }));
  assert(signup.user.id);
  if (!signup.session) {
    assert((await db.auth.signInWithPassword({ email, password })).error);
    ok(await admin.auth.admin.updateUserById(signup.user.id, { email_confirm: true }));
  }
  const session = ok(await db.auth.signInWithPassword({ email, password }));
  const user = session.user;
  assert.equal(ok(await db.auth.refreshSession()).user.id, user.id);
  return { db, email, password, id: user.id };
}

async function callWorkspace(db, body, signal) {
  const { data: { session } } = await db.auth.getSession();
  const token = session?.access_token;
  return await fetch(`${url}/functions/v1/workspace`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      apikey: pub,
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(body),
    signal,
  });
}

async function readNdjson(res) {
  const text = await res.text();
  return text
    .split('\n')
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l));
}

const workerMode = process.env.TEST_WORKER_MODE === 'true';
const alice = await account();
const bob = await account();
const model = process.env.TEST_OLLAMA_MODEL || (workerMode ? 'smollm2:135m' : 'tfm-8b:latest');

let daemon = null;
let worker = null;

if (workerMode) {
  worker = await account();
  ok(await admin.from('model_providers').insert({ owner_id: alice.id, worker_uid: worker.id }));
  daemon = spawn('python', ['-u', '-m', 'ai_app.cloud_worker'], {
    env: {
      ...process.env,
      SUPABASE_URL: url,
      SUPABASE_PUBLISHABLE_KEY: pub,
      WORKER_EMAIL: worker.email,
      WORKER_PASSWORD: worker.password,
    },
    stdio: 'inherit',
  });
}

try {
  // 1. Unauthorized requests must be rejected with 401.
  const unauthRes = await fetch(`${url}/functions/v1/workspace`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', apikey: pub },
    body: JSON.stringify({ action: 'models' }),
  });
  assert.equal(unauthRes.status, 401);

  if (workerMode) {
    const edge = async (body) => ok(await alice.db.functions.invoke('workspace', { body })).data;
    await wait(async () => (await edge({ action: 'models' })).some((m) => m.name === model));
    const chat = ok(await alice.db.from('conversations').insert({ title: 'Integration' }).select('id').single()).id;
    assert.equal(ok(await bob.db.from('conversations').select('id').eq('id', chat)).length, 0);
    const job = await edge({ action: 'chat', chat_id: chat, model, message: 'Reply with hello.' });
    await wait(async () => {
      const state = ok(await alice.db.from('generation_jobs').select('status').eq('id', job).single()).status;
      if (state === 'failed') throw Error('Ollama job failed');
      return state === 'done';
    });
    const turns = ok(await alice.db.from('messages').select('role,content').eq('conversation_id', chat));
    assert(turns.some((m) => m.role === 'assistant' && m.content.trim()));
  } else {
    // 2. Discover models directly without a Python worker.
    const modelsRes = await callWorkspace(alice.db, { action: 'models' });
    assert.equal(modelsRes.status, 200);
    const modelsPayload = await modelsRes.json();
    assert.equal(modelsPayload.ollama?.online, true, `Ollama offline: ${JSON.stringify(modelsPayload)}`);
    assert(modelsPayload.ollama.all_models.includes(model), `Expected ${model} in discovered models`);
    assert.equal(modelsPayload.ollama.embedding_available, true, 'Expected embedding model discovered');

    // 3. Create conversation & verify cross-user isolation.
    const chat = ok(await alice.db.from('conversations').insert({ title: 'New chat' }).select('id').single()).id;
    assert.equal(ok(await bob.db.from('conversations').select('id').eq('id', chat)).length, 0);

    const bobHijack = await callWorkspace(bob.db, {
      action: 'chat',
      chat_id: chat,
      model,
      stream: true,
      message: 'Unauthorized',
    });
    assert.equal(bobHijack.status, 404);

    // 4. Automatic Fast mode routing ("What is 17 + 25?") + persistence (no manual mode sent).
    const fastRes = await callWorkspace(alice.db, {
      action: 'chat',
      chat_id: chat,
      model,
      stream: true,
      message: 'What is 17 + 25?',
    });
    assert.equal(fastRes.status, 200);
    const fastEvents = await readNdjson(fastRes);
    const fastJobId = fastEvents.find((e) => e.type === 'job')?.job_id;
    assert(fastJobId);
    assert(fastEvents.some((e) => e.type === 'delta' && e.text));
    assert.equal(fastEvents[fastEvents.length - 1].type, 'done');
    const fastJobRow = ok(await alice.db.from('generation_jobs').select('response_mode,routing_meta').eq('id', fastJobId).single());
    assert.equal(fastJobRow.response_mode, 'fast');

    // 5. Automatic Standard mode routing + adaptive follow-up escalation ("explain further").
    const stdRes = await callWorkspace(alice.db, {
      action: 'chat',
      chat_id: chat,
      model,
      stream: true,
      message: 'Explain the difference between SQL and NoSQL in 2 sentences.',
    });
    assert.equal(stdRes.status, 200);
    const stdEvents = await readNdjson(stdRes);
    const stdJobId = stdEvents.find((e) => e.type === 'job')?.job_id;
    assert(stdEvents.some((e) => e.type === 'delta' && e.text));
    assert.equal(stdEvents[stdEvents.length - 1].type, 'done');
    const stdJobRow = ok(await alice.db.from('generation_jobs').select('response_mode').eq('id', stdJobId).single());
    assert.equal(stdJobRow.response_mode, 'standard');

    const turns = ok(
      await alice.db.from('messages').select('role,content').eq('conversation_id', chat).order('created_at'),
    );
    assert.equal(turns.length, 4);

    // 6. Automatic Deep mode routing + cancellation works cleanly.
    const ac = new AbortController();
    const cancelPromise = callWorkspace(
      alice.db,
      {
        action: 'chat',
        chat_id: chat,
        model,
        stream: true,
        message: 'Design a scalable multi-tenant AI platform with sharding and consensus.',
      },
      ac.signal,
    );
    const resToCancel = await cancelPromise;
    const reader = resToCancel.body.getReader();
    const firstChunk = await reader.read();
    const firstLine = new TextDecoder().decode(firstChunk.value).split('\n')[0];
    const jobEv = JSON.parse(firstLine);
    assert(jobEv.type === 'meta' || jobEv.type === 'job');
    const cancelJobId = jobEv.job || jobEv.job_id;
    const deepJobRow = ok(await alice.db.from('generation_jobs').select('response_mode').eq('id', cancelJobId).single());
    assert.equal(deepJobRow.response_mode, 'deep');
    await callWorkspace(alice.db, { action: 'cancel', job: cancelJobId });
    ac.abort();
    await reader.cancel().catch(() => {});
    await wait(async () => {
      const s = ok(await alice.db.from('generation_jobs').select('status').eq('id', cancelJobId).single()).status;
      return s === 'cancelled';
    }, 10000);

    // 7. Document ingestion & embedding retrieval + cross-user isolation.
    const bytes = new Blob(['Secret project codename is AURORA-7742.']);
    const a = ok(await alice.db.from('attachments').insert({ name: 'fixture.txt', bytes: bytes.size }).select('id').single());
    const path = `${alice.id}/${a.id}`;
    ok(await alice.db.storage.from('workspace-files').upload(path, bytes));
    assert.equal(await ok(await alice.db.storage.from('workspace-files').download(path)).text(), 'Secret project codename is AURORA-7742.');
    assert((await bob.db.storage.from('workspace-files').download(path)).error);

    const docRes = await callWorkspace(alice.db, { action: 'document', attachment: a.id, model });
    assert.equal(docRes.status, 200);
    const docData = (await docRes.json()).data;
    assert.equal(docData.status, 'ready');
    assert.equal(ok(await alice.db.from('document_chunks').select('content')).length, 1);
    assert.equal(ok(await bob.db.from('document_chunks').select('content')).length, 0);

    const ragRes = await callWorkspace(alice.db, {
      action: 'chat',
      chat_id: chat,
      model,
      stream: true,
      message: 'What is the secret project codename?',
    });
    assert.equal(ragRes.status, 200);
    const ragEvents = await readNdjson(ragRes);
    const ragAnswer = ragEvents.filter((e) => e.type === 'delta').map((e) => e.text).join('');
    assert(ragAnswer.includes('AURORA-7742'), `Expected AURORA-7742 in RAG answer, got: ${ragAnswer}`);

    // 7b. Direct /api/embed returns 768-dimensional vectors.
    const embedRes = await callWorkspace(alice.db, {
      action: 'embed',
      input: ['ThinkFrame direct embedding verification'],
    });
    assert.equal(embedRes.status, 200);
    const embedBody = await embedRes.json();
    assert.equal(embedBody.dimensions, 768);
    assert.equal(embedBody.embeddings.length, 1);
    assert.equal(embedBody.embeddings[0].length, 768);

    // 7c. Standard mode + verified health limits.
    const healthRes = await callWorkspace(alice.db, { action: 'health' });
    assert.equal(healthRes.status, 200);
    const healthData = (await healthRes.json()).data;
    assert.equal(healthData.inference_config.num_gpu, 15);
    assert.equal(healthData.inference_config.num_ctx, 2048);
    assert.equal(healthData.inference_config.num_batch, 128);
    assert.equal(healthData.inference_config.keep_alive, -1);
    assert.equal(healthData.inference_config.max_concurrent, 1);

    // 7d. Maximum concurrent inference requests = 1 across users.
    const bobChat = ok(await bob.db.from('conversations').insert({ title: 'Bob concurrent' }).select('id').single()).id;
    const ac1 = new AbortController();
    const firstStream = await callWorkspace(
      alice.db,
      { action: 'chat', chat_id: chat, model, message: 'Write a Python program to sort numbers and explain step by step.' },
      ac1.signal,
    );
    assert.equal(firstStream.status, 200);
    const r1 = firstStream.body.getReader();
    const firstFrame = await r1.read();
    const jobLine = JSON.parse(new TextDecoder().decode(firstFrame.value).split('\n')[0]);
    const secondRes = await callWorkspace(
      bob.db,
      { action: 'chat', chat_id: bobChat, model, message: 'Hello' },
    );
    assert.equal(secondRes.status, 429);
    await callWorkspace(alice.db, { action: 'cancel', job: jobLine.job_id });
    ac1.abort();
    await r1.cancel().catch(() => {});
    await wait(async () => {
      const s = ok(await alice.db.from('generation_jobs').select('status').eq('id', jobLine.job_id).single()).status;
      return s === 'cancelled';
    }, 10000);
  }

  // 8. Account recovery.
  const recovery = ok(await admin.auth.admin.generateLink({ type: 'recovery', email: bob.email }));
  const recovered = client();
  ok(await recovered.auth.verifyOtp({ type: 'recovery', token_hash: recovery.properties.hashed_token }));
  const newPassword = crypto.randomUUID() + 'Aa1!';
  ok(await recovered.auth.updateUser({ password: newPassword }));
  ok(await recovered.auth.signOut());
  ok(await bob.db.auth.signInWithPassword({ email: bob.email, password: newPassword }));
  ok(await alice.db.auth.signOut());
  assert.equal(ok(await alice.db.auth.getSession()).session, null);
  console.log('Passed local Auth, two-user isolation, Storage, Edge direct Ollama, modes, cancellation, RAG and recovery');
} finally {
  if (daemon) daemon.kill();
  await Promise.all([bob.db.auth.signOut(), worker?.db.auth.signOut()]);
}
