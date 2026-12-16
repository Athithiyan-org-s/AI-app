// Sequential live streaming & resilience acceptance tests against local Supabase Edge Runtime + Ollama + ngrok (Python worker stopped).
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { createClient } from '@supabase/supabase-js';

const status = JSON.parse(
  execFileSync(
    process.platform === 'win32' ? 'npx.cmd' : 'npx',
    ['--no-install', 'supabase', 'status', '-o', 'json'],
    { encoding: 'utf8', shell: process.platform === 'win32' },
  ),
);
const url = status.API_URL;
assert(['localhost', '127.0.0.1'].includes(new URL(url).hostname));
const pub = status.PUBLISHABLE_KEY || status.ANON_KEY;
const options = { auth: { persistSession: false, autoRefreshToken: false, detectSessionInUrl: false } };
const client = () => createClient(url, pub, options);
const admin = createClient(url, status.SECRET_KEY || status.SERVICE_ROLE_KEY, options);
const model = process.env.TEST_OLLAMA_MODEL || 'tfm-8b:latest';

function ok(r) {
  if (r.error) throw Error(r.error.message);
  return r.data;
}

function activeSlotCount() {
  const out = execFileSync(
    'docker',
    [
      'exec',
      'supabase_db_ai-app-development',
      'psql',
      '-U',
      'postgres',
      '-d',
      'postgres',
      '-tAc',
      'SELECT count(*) FROM workspace_private.inference_slots WHERE ticket IS NOT NULL;',
    ],
    { encoding: 'utf8' },
  ).trim();
  return Number.parseInt(out || '0', 10);
}

async function wait(fn, ms = 30000) {
  const end = Date.now() + ms;
  do {
    const result = await fn();
    if (result) return result;
    await delay(400);
  } while (Date.now() < end);
  throw Error('Timed out waiting for condition');
}

async function createUser() {
  const db = client();
  const password = crypto.randomUUID() + 'Aa1!';
  const email = `stream-live-${crypto.randomUUID().slice(0, 8)}@example.org`;
  const signup = ok(await db.auth.signUp({ email, password }));
  if (!signup.session) {
    ok(await admin.auth.admin.updateUserById(signup.user.id, { email_confirm: true }));
  }
  const session = ok(await db.auth.signInWithPassword({ email, password }));
  return { db, email, password, id: session.user.id };
}

async function callWorkspace(db, body, signal) {
  const { data: { session } } = await db.auth.getSession();
  return fetch(`${url}/functions/v1/workspace`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      apikey: pub,
      Authorization: `Bearer ${session.access_token}`,
    },
    body: JSON.stringify(body),
    signal,
  });
}

async function consumeStream(res) {
  const startedAt = Date.now();
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  const events = [];
  const phases = new Map();
  let firstStatusMs = null;
  let firstThinkingMs = null;
  let firstDeltaMs = null;
  let deltaCount = 0;
  let answer = '';
  let stats = null;
  let job = null;
  let terminal = null;

  while (true) {
    const { value, done } = await reader.read();
    if (value) {
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() ?? '';
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        const t = Date.now() - startedAt;
        events.push({ ...ev, t });
        if (ev.type === 'job') job = ev;
        if (ev.type === 'status') {
          if (firstStatusMs === null) firstStatusMs = t;
          const phase = ev.phase || 'unknown';
          phases.set(phase, (phases.get(phase) || 0) + 1);
          if (phase === 'thinking' && firstThinkingMs === null) firstThinkingMs = t;
        }
        if (ev.type === 'delta' && ev.text) {
          deltaCount += 1;
          if (firstDeltaMs === null) firstDeltaMs = t;
          answer += ev.text;
        }
        if (ev.type === 'stats') stats = ev.stats;
        if (ev.type === 'done' || ev.type === 'error') terminal = ev;
      }
    }
    if (done) break;
  }
  if (buf.trim()) {
    const ev = JSON.parse(buf);
    events.push({ ...ev, t: Date.now() - startedAt });
    if (ev.type === 'done' || ev.type === 'error') terminal = ev;
  }

  return {
    elapsedMs: Date.now() - startedAt,
    job,
    phases: Object.fromEntries(phases),
    statusCount: [...phases.values()].reduce((a, b) => a + b, 0),
    firstStatusMs,
    firstThinkingMs,
    firstDeltaMs,
    deltaCount,
    answer,
    stats,
    terminal,
    events,
  };
}

const startedIso = new Date().toISOString();
const alice = await createUser();
const bob = await createUser();

try {
  // Verify Python worker is NOT running.
  const workerCount = execFileSync(
    'powershell',
    [
      '-NoProfile',
      '-Command',
      "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'cloud_worker' -and $_.CommandLine -notmatch 'Get-CimInstance' }).Count",
    ],
    { encoding: 'utf8' },
  ).trim();
  assert.equal(Number.parseInt(workerCount || '0', 10), 0, 'Python cloud_worker must remain stopped');

  // 1. Health, slot-status, and limits telemetry check.
  const healthRes = await callWorkspace(alice.db, { action: 'health' });
  assert.equal(healthRes.status, 200);
  const healthData = (await healthRes.json()).data;
  assert.equal(healthData.provider, 'ollama');
  assert.equal(healthData.online, true);
  assert.equal(healthData.inference_config.num_gpu, 15);
  assert.equal(healthData.inference_config.num_ctx, 2048);
  assert.equal(healthData.inference_config.num_batch, 128);
  assert.equal(healthData.inference_config.keep_alive, -1);
  assert.equal(healthData.inference_config.max_concurrent, 1);
  assert.equal(healthData.limits.free_wall_clock_s, 150);
  assert.equal(healthData.limits.paid_wall_clock_s, 400);
  assert.equal(healthData.limits.configured_budget_ms, 132000);
  assert.equal(healthData.limits.stream_idle_timeout_ms, 45000);
  assert.equal(healthData.limits.worker_free_architecture, true);
  const slotStatusRes = await callWorkspace(alice.db, { action: 'slot_status' });
  assert.equal(slotStatusRes.status, 200);
  const slotStatusData = (await slotStatusRes.json()).data;
  assert.equal(slotStatusData.state, 'idle');
  assert.equal(slotStatusData.busy, false);
  console.log('HEALTH_AND_SLOT_OK', JSON.stringify({ limits: healthData.limits, slot: slotStatusData }));

  const chat = ok(await alice.db.from('conversations').insert({ title: 'Streaming Resilience Live' }).select('id').single()).id;

  // 2. Fast mode ("What is 17 + 25?") — must clear any stale expired slot and complete fast.
  const fastKey = crypto.randomUUID();
  const fastRes = await callWorkspace(alice.db, {
    action: 'chat',
    chat_id: chat,
    model,
    stream: true,
    idempotency_key: fastKey,
    message: 'What is 17 + 25?',
  });
  assert.equal(fastRes.status, 200);
  const fastRun = await consumeStream(fastRes);
  assert.equal(fastRun.job?.mode, 'fast');
  assert.equal(fastRun.terminal?.type, 'done', `Fast failed: ${JSON.stringify(fastRun.terminal)}`);
  assert(fastRun.answer.includes('42'), `Expected 42 in fast answer: ${fastRun.answer}`);
  await delay(300);
  assert.equal(activeSlotCount(), 0, 'Slot must be released after fast response');
  console.log('FAST_OK', JSON.stringify({
    elapsedMs: fastRun.elapsedMs,
    firstDeltaMs: fastRun.firstDeltaMs,
    phases: fastRun.phases,
    eval_count: fastRun.stats?.eval_count ?? null,
    answerChars: fastRun.answer.length,
    slotCountAfter: activeSlotCount(),
  }));

  // 3. Idempotency check: same idempotency_key returns 409 duplicate_request and creates NO duplicate user message.
  const dupRes = await callWorkspace(alice.db, {
    action: 'chat',
    chat_id: chat,
    model,
    stream: true,
    idempotency_key: fastKey,
    message: 'What is 17 + 25?',
  });
  assert.equal(dupRes.status, 409);
  const dupBody = await dupRes.json();
  assert.equal(dupBody.code, 'duplicate_request');
  const msgsAfterDup = ok(await alice.db.from('messages').select('id,role,content').eq('conversation_id', chat).order('created_at'));
  assert.equal(msgsAfterDup.filter((m) => m.role === 'user').length, 1, 'Duplicate idempotency key must not duplicate user row');
  assert.equal(activeSlotCount(), 0, 'Slot must be released after duplicate rejection');
  console.log('IDEMPOTENCY_OK', JSON.stringify(dupBody));

  // 4. Standard mode with thinking/generating phases & keepalives.
  const stdRes = await callWorkspace(alice.db, {
    action: 'chat',
    chat_id: chat,
    model,
    stream: true,
    idempotency_key: crypto.randomUUID(),
    message: 'Explain how TLS certificates prevent man-in-the-middle attacks cleanly.',
  });
  assert.equal(stdRes.status, 200);
  const stdRun = await consumeStream(stdRes);
  assert.equal(stdRun.job?.mode, 'standard');
  assert.equal(stdRun.terminal?.type, 'done', `Standard failed: ${JSON.stringify(stdRun.terminal)}`);
  assert(stdRun.deltaCount > 5, 'Expected streamed delta tokens in standard mode');
  assert(stdRun.statusCount >= 2, 'Expected phase/keepalive status events in standard mode');
  await delay(300);
  assert.equal(activeSlotCount(), 0, 'Slot must be released after standard response');
  console.log('STANDARD_OK', JSON.stringify({
    elapsedMs: stdRun.elapsedMs,
    firstThinkingMs: stdRun.firstThinkingMs,
    firstDeltaMs: stdRun.firstDeltaMs,
    phases: stdRun.phases,
    deltaCount: stdRun.deltaCount,
    answerChars: stdRun.answer.length,
    eval_count: stdRun.stats?.eval_count ?? null,
    slotCountAfter: activeSlotCount(),
  }));

  // 5. Exact previously failed Deep prompt.
  const deepChat = ok(await bob.db.from('conversations').insert({ title: 'Deep Reproduction Check' }).select('id').single()).id;
  const deepRes = await callWorkspace(bob.db, {
    action: 'chat',
    chat_id: deepChat,
    model,
    stream: true,
    idempotency_key: crypto.randomUUID(),
    message: 'Design a scalable multi-tenant AI platform with sharding, backpressure, fault isolation, consensus guarantees, and zero-downtime deployment.',
  });
  assert.equal(deepRes.status, 200);
  const deepRun = await consumeStream(deepRes);
  assert.equal(deepRun.job?.mode, 'deep');
  assert(deepRun.phases.thinking >= 1 || deepRun.deltaCount > 0, 'Expected active thinking or delta progress');
  assert(
    deepRun.terminal?.type === 'done' ||
      (deepRun.terminal?.type === 'error' &&
        ['token_budget_exhausted', 'edge_budget_exceeded', 'timeout'].includes(deepRun.terminal?.code)),
    `Unexpected deep terminal event: ${JSON.stringify(deepRun.terminal)}`,
  );
  if (deepRun.terminal?.type === 'done') {
    assert(deepRun.answer.trim().length > 100, 'Expected substantive deep answer');
  } else {
    assert.equal(deepRun.terminal.partial_saved, true, 'If token budget or Edge budget reached, partial answer must be preserved');
  }
  await delay(400);
  assert.equal(activeSlotCount(), 0, 'Slot must be released after deep generation');
  const deepJobRow = ok(await bob.db.from('generation_jobs').select('status,response_mode,error_code,done_reason,termination_reason').eq('id', deepRun.job.job_id).single());
  const deepMsgs = ok(await bob.db.from('messages').select('id,role,content,metadata').eq('conversation_id', deepChat).order('created_at'));
  const deepAssistant = deepMsgs.find((m) => m.role === 'assistant');
  assert(deepAssistant && deepAssistant.content.trim().length > 0, 'Assistant answer must persist in Postgres');
  assert(deepAssistant.metadata && deepAssistant.metadata.termination_reason, 'Phase 9 telemetry must persist in messages.metadata');
  console.log('DEEP_OK', JSON.stringify({
    elapsedMs: deepRun.elapsedMs,
    firstThinkingMs: deepRun.firstThinkingMs,
    firstDeltaMs: deepRun.firstDeltaMs,
    phases: deepRun.phases,
    deltaCount: deepRun.deltaCount,
    answerChars: deepRun.answer.length,
    terminal: deepRun.terminal,
    jobRow: deepJobRow,
    eval_count: deepRun.stats?.eval_count ?? null,
    tokens_per_sec: deepRun.stats?.tokens_per_sec ?? null,
    app_overhead_ms: deepRun.stats?.app_overhead_ms ?? null,
    done_reason: deepRun.stats?.done_reason ?? deepJobRow.done_reason ?? null,
    slotCountAfter: activeSlotCount(),
  }));

  // 5b. Factory Math + LaTeX + INR + Quadratic + Table + Continue Response verification.
  const mathChat = ok(await bob.db.from('conversations').insert({ title: 'Factory Math Continue Check' }).select('id').single()).id;
  const mathPrompt = [
    'Solve both steps and include the exact table:',
    '1. A factory produces 240 products in 8 hours using 6 machines. How many products can 10 machines produce in 12 hours at the same rate? Show formulas using LaTeX.',
    '2. If each unit costs ₹150 and we sell 250 units, compute revenue. Solve x^2 - 5x + 6 = 0 with quadratic formula.',
    '3. Summarize results in a Markdown table.',
  ].join('\n');
  const mathRes = await callWorkspace(bob.db, {
    action: 'chat',
    chat_id: mathChat,
    model,
    stream: true,
    idempotency_key: crypto.randomUUID(),
    message: mathPrompt,
  });
  assert.equal(mathRes.status, 200);
  const mathRun = await consumeStream(mathRes);
  assert(
    mathRun.terminal?.type === 'done' ||
      (mathRun.terminal?.type === 'error' &&
        ['token_budget_exhausted', 'edge_budget_exceeded', 'timeout'].includes(mathRun.terminal?.code)),
    `Unexpected math terminal event: ${JSON.stringify(mathRun.terminal)}`,
  );
  await delay(400);
  assert.equal(activeSlotCount(), 0, 'Slot must be released after math run');
  let finalMathMsgs = ok(await bob.db.from('messages').select('id,role,content,metadata').eq('conversation_id', mathChat).order('created_at'));
  const partialBeforeContinue = finalMathMsgs.find((m) => m.role === 'assistant')?.content || '';
  assert(partialBeforeContinue.trim().length > 40, 'Math run must persist substantial answer/partial');

  let continueInfo = { skipped: true, reason: 'already_complete' };
  if (mathRun.terminal?.type !== 'done') {
    const contRes = await callWorkspace(bob.db, {
      action: 'continue',
      chat_id: mathChat,
      model,
      stream: true,
      idempotency_key: crypto.randomUUID(),
    });
    assert.equal(contRes.status, 200, 'Continue response must start cleanly without slot lock');
    const contRun = await consumeStream(contRes);
    assert(
      contRun.terminal?.type === 'done' || contRun.terminal?.code === 'token_budget_exhausted',
      `Unexpected continue terminal: ${JSON.stringify(contRun.terminal)}`,
    );
    await delay(400);
    assert.equal(activeSlotCount(), 0, 'Slot must be released after continue run');
    finalMathMsgs = ok(await bob.db.from('messages').select('id,role,content,metadata').eq('conversation_id', mathChat).order('created_at'));
    assert.equal(finalMathMsgs.filter((m) => m.role === 'user').length, 1, 'Continue must NOT duplicate user turn');
    assert.equal(finalMathMsgs.filter((m) => m.role === 'assistant').length, 1, 'Continue must update existing assistant turn');
    const continuedContent = finalMathMsgs.find((m) => m.role === 'assistant')?.content || '';
    assert(continuedContent.length > partialBeforeContinue.length, 'Continue must extend partial answer');
    continueInfo = {
      skipped: false,
      elapsedMs: contRun.elapsedMs,
      beforeChars: partialBeforeContinue.length,
      afterChars: continuedContent.length,
      terminal: contRun.terminal,
    };
  }
  console.log('MATH_AND_CONTINUE_OK', JSON.stringify({
    elapsedMs: mathRun.elapsedMs,
    mode: mathRun.job?.mode,
    terminal: mathRun.terminal,
    partialChars: partialBeforeContinue.length,
    continueInfo,
    slotCountAfter: activeSlotCount(),
  }));

  if (continueInfo.skipped) {
    const detContinueChat = ok(await bob.db.from('conversations').insert({ title: 'Continue Truncated Table Live' }).select('id').single()).id;
    const prefix = 'Here is the powers of 2 table:\n\n| n | 2^n |\n| --- | --- |\n| 1 | 2 |\n| 2 |';
    ok(await admin.from('messages').insert({ owner_id: bob.id, conversation_id: detContinueChat, role: 'user', content: 'Create a 4-row Markdown table showing Powers of 2 for n = 1, 2, 3, 4.' }));
    ok(await admin.from('messages').insert({
      owner_id: bob.id,
      conversation_id: detContinueChat,
      role: 'assistant',
      content: prefix,
      metadata: { done_reason: 'length', termination_reason: 'token_budget_exhausted', truncated: true },
    }));
    const detContRes = await callWorkspace(bob.db, {
      action: 'continue',
      chat_id: detContinueChat,
      model,
      stream: true,
      idempotency_key: crypto.randomUUID(),
    });
    assert.equal(detContRes.status, 200);
    const detContRun = await consumeStream(detContRes);
    assert.equal(detContRun.terminal?.type, 'done', `Continue failed: ${JSON.stringify(detContRun.terminal)}`);
    await delay(400);
    assert.equal(activeSlotCount(), 0, 'Slot must be released after deterministic live continue');
    const detMsgs = ok(await bob.db.from('messages').select('role,content,metadata').eq('conversation_id', detContinueChat).order('created_at'));
    assert.equal(detMsgs.filter((m) => m.role === 'user').length, 1, 'Continue must NOT duplicate user turn');
    assert.equal(detMsgs.filter((m) => m.role === 'assistant').length, 1, 'Continue must merge into single assistant row');
    const mergedText = detMsgs.find((m) => m.role === 'assistant')?.content || '';
    assert(mergedText.startsWith(prefix), 'Merged text must preserve existing partial prefix verbatim');
    assert(mergedText.length > prefix.length, 'Merged text must append continuation content');
    assert.equal((mergedText.match(/\| n \| 2\^n \|/g) || []).length, 1, 'Table header must not be duplicated');
    console.log('CONTINUE_LIVE_OK', JSON.stringify({
      elapsedMs: detContRun.elapsedMs,
      prefixChars: prefix.length,
      mergedChars: mergedText.length,
      appendedPreview: mergedText.slice(prefix.length).trim().slice(0, 140),
      slotCountAfter: activeSlotCount(),
    }));
  }

  // 5c. Passive client TCP disconnect must keep slot active until upstream Ollama finishes cleanly (no overlap / no false cancel).
  const passiveChat = ok(await bob.db.from('conversations').insert({ title: 'Passive Disconnect Recovery' }).select('id').single()).id;
  const passiveAc = new AbortController();
  const passiveRes = await callWorkspace(
    bob.db,
    {
      action: 'chat',
      chat_id: passiveChat,
      model,
      stream: true,
      idempotency_key: crypto.randomUUID(),
      message: 'Reply concisely with the sum 12 + 30.',
    },
    passiveAc.signal,
  );
  assert.equal(passiveRes.status, 200);
  const passiveReader = passiveRes.body.getReader();
  const passiveFirst = await passiveReader.read();
  const passiveJob = JSON.parse(new TextDecoder().decode(passiveFirst.value).split('\n')[0]);
  passiveAc.abort();
  await passiveReader.cancel().catch(() => {});
  await wait(async () => {
    const row = ok(await bob.db.from('generation_jobs').select('status,termination_reason').eq('id', passiveJob.job_id).single());
    return row.status === 'done';
  }, 45000);
  await wait(() => activeSlotCount() === 0, 10000);
  const passiveMsgs = ok(await bob.db.from('messages').select('role,content').eq('conversation_id', passiveChat).order('created_at'));
  assert.equal(passiveMsgs.filter((m) => m.role === 'assistant').length, 1, 'Passive client drop must finish and persist completed response');
  console.log('PASSIVE_DISCONNECT_SURVIVED_OK', JSON.stringify({
    jobId: passiveJob.job_id,
    savedAnswer: passiveMsgs.find((m) => m.role === 'assistant')?.content?.trim(),
    slotCountAfter: activeSlotCount(),
  }));

  // 6. Cancellation -> immediate slot release -> clean retry without duplicate user message!
  const cancelChat = ok(await bob.db.from('conversations').insert({ title: 'Cancel & Retry Flow' }).select('id').single()).id;
  const ac = new AbortController();
  const cancelRes = await callWorkspace(
    bob.db,
    {
      action: 'chat',
      chat_id: cancelChat,
      model,
      stream: true,
      idempotency_key: crypto.randomUUID(),
      message: 'Prove step by step why the square root of 2 is irrational and verify every lemma carefully.',
    },
    ac.signal,
  );
  assert.equal(cancelRes.status, 200);
  const cancelReader = cancelRes.body.getReader();
  const firstFrame = await cancelReader.read();
  const jobLine = JSON.parse(new TextDecoder().decode(firstFrame.value).split('\n')[0]);
  assert.equal(jobLine.type, 'job');
  assert.equal(jobLine.mode, 'deep');

  await callWorkspace(bob.db, { action: 'cancel', job: jobLine.job_id });
  ac.abort();
  await cancelReader.cancel().catch(() => {});
  await wait(async () => {
    const row = ok(await bob.db.from('generation_jobs').select('status').eq('id', jobLine.job_id).single());
    return row.status === 'cancelled';
  }, 15000);
  await wait(() => activeSlotCount() === 0, 10000);

  // Immediately run safe retry without waiting for TTL!
  const retryRes = await callWorkspace(bob.db, {
    action: 'retry',
    chat_id: cancelChat,
    model,
    stream: true,
    idempotency_key: crypto.randomUUID(),
  });
  assert.equal(retryRes.status, 200, 'Retry immediately after cancellation must not hit Model busy');
  const retryRun = await consumeStream(retryRes);
  assert.equal(retryRun.terminal?.type, 'done', `Retry failed: ${JSON.stringify(retryRun.terminal)}`);
  const cancelChatMsgs = ok(await bob.db.from('messages').select('id,role,content').eq('conversation_id', cancelChat).order('created_at'));
  assert.equal(cancelChatMsgs.filter((m) => m.role === 'user').length, 1, 'Retry must NOT duplicate user message');
  assert.equal(cancelChatMsgs.filter((m) => m.role === 'assistant').length, 1, 'Retry must produce 1 assistant response');
  assert.equal(activeSlotCount(), 0, 'Slot must be released after retry');
  console.log('CANCEL_AND_RETRY_OK', JSON.stringify({
    cancelledJob: jobLine.job_id,
    retryElapsedMs: retryRun.elapsedMs,
    retryMode: retryRun.job?.mode,
    retryAnswerChars: retryRun.answer.length,
    userMessageCount: cancelChatMsgs.filter((m) => m.role === 'user').length,
    slotCountAfter: activeSlotCount(),
  }));

  // 7. Verify Edge Runtime logs have no CPU limit or early termination errors during this test run.
  const logs = execFileSync('docker', ['logs', '--since', startedIso, 'supabase_edge_runtime_ai-app-development'], { encoding: 'utf8' });
  const cpuHits = (logs.match(/CPU time soft limit reached/gi) || []).length;
  const earlyKills = (logs.match(/early termination has been triggered/gi) || []).length;
  console.log('EDGE_LOG_CHECK', JSON.stringify({ cpuHits, earlyKills }));
  assert.equal(cpuHits, 0, 'Expected zero Edge CPU soft limit hits');
  assert.equal(earlyKills, 0, 'Expected zero Edge early termination kills');

  console.log('ALL_LIVE_STREAMING_TESTS_PASSED');
} finally {
  await Promise.all([
    alice.db.auth.signOut().catch(() => {}),
    bob.db.auth.signOut().catch(() => {}),
  ]);
}
