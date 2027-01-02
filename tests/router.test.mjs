import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { transformSync } from 'esbuild';

const tsSource = readFileSync(new URL('../supabase/functions/workspace/router.ts', import.meta.url), 'utf8');
const { code } = transformSync(tsSource, { loader: 'ts', format: 'esm' });
const mod = await import('data:text/javascript;base64,' + Buffer.from(code, 'utf8').toString('base64'));
const { routeReasoning } = mod;

test('benchmark classification cases match expected internal reasoning modes', () => {
  const cases = [
    ['Hello', 'fast', false],
    ['What is 17 + 25?', 'fast', false],
    ['Translate Hello into Tamil', 'fast', false],
    ['Explain artificial intelligence', 'standard', true],
    ['Write a Python program to sort numbers', 'standard', true],
    ['Explain the difference between SQL and NoSQL', 'standard', true],
    ['Solve a complex multi-step mathematical proof', 'deep', true],
    ['Debug a distributed system with concurrency failures', 'deep', true],
    ['Design a scalable multi-tenant AI platform', 'deep', true],
  ];

  for (const [message, expectedMode, expectedThink] of cases) {
    const res = routeReasoning({ message });
    assert.equal(res.mode, expectedMode, `Expected "${message}" -> ${expectedMode}, got ${res.mode} (${JSON.stringify(res.signals)})`);
    assert.equal(res.think, expectedThink, `Expected think=${expectedThink} for "${message}"`);
  }
});

test('handles short-but-complex and long-but-simple prompts without relying on length', () => {
  assert.equal(routeReasoning({ message: 'Prove √2 is irrational' }).mode, 'deep');
  assert.equal(routeReasoning({ message: 'Debug deadlock' }).mode, 'deep');
  assert.equal(routeReasoning({ message: 'Design Raft consensus' }).mode, 'deep');

  const longGreetingAndTranslate =
    "Hello! I hope you are doing wonderfully today. Could you please translate the single greeting word 'Welcome' into Tamil for me? Thank you very much!";
  assert.equal(routeReasoning({ message: longGreetingAndTranslate }).mode, 'fast');

  const longGrammar =
    'Please fix any spelling and grammar mistakes in this short sentence: She go to the market yesterday and buy apple.';
  assert.equal(routeReasoning({ message: longGrammar }).mode, 'fast');
});

test('handles Tamil prompts across Fast, Standard, and Deep complexity', () => {
  assert.equal(routeReasoning({ message: 'வணக்கம்' }).mode, 'fast');
  assert.equal(routeReasoning({ message: 'Hello என்பதை தமிழில் மொழிபெயர்க்கவும்' }).mode, 'fast');
  assert.equal(routeReasoning({ message: 'செயற்கை நுண்ணறிவு என்றால் என்ன? விளக்குக' }).mode, 'standard');
  assert.equal(
    routeReasoning({ message: 'பரவலாக்கப்பட்ட தரவுத்தளத்தில் concurrency பிழையை சரிசெய்து கட்டமைக்கவும்' }).mode,
    'deep',
  );
});

test('adapts to context-dependent follow-ups without locking the conversation', () => {
  const deepFollow = routeReasoning({
    message: 'continue',
    history: [
      { role: 'user', content: 'Design a scalable multi-tenant AI platform' },
      { role: 'assistant', content: 'Here is part 1...' },
    ],
    previousJob: { mode: 'deep', status: 'done' },
  });
  assert.equal(deepFollow.mode, 'deep');

  const escalateFromFast = routeReasoning({
    message: 'explain further',
    history: [
      { role: 'user', content: 'What is 17 + 25?' },
      { role: 'assistant', content: '42' },
    ],
    previousJob: { mode: 'fast', status: 'done' },
  });
  assert.equal(escalateFromFast.mode, 'standard');
  assert.equal(escalateFromFast.escalated, true);

  const escalateFromStd = routeReasoning({
    message: 'fix this',
    history: [
      { role: 'user', content: 'Write a Python program to sort numbers' },
      { role: 'assistant', content: 'def sort_nums(a): ...' },
    ],
    previousJob: { mode: 'standard', status: 'done' },
  });
  assert.equal(escalateFromStd.mode, 'deep');
  assert.equal(escalateFromStd.escalated, true);

  // Switching back to a simple prompt after a Deep turn must NOT stay locked in Deep.
  const backToFast = routeReasoning({
    message: 'What is 5 + 5?',
    history: [
      { role: 'user', content: 'Design a scalable multi-tenant AI platform' },
      { role: 'assistant', content: 'Architecture overview...' },
    ],
    previousJob: { mode: 'deep', status: 'done' },
  });
  assert.equal(backToFast.mode, 'fast');
});

test('falls back to Standard on low-confidence ambiguous prompts and escalates bounded retries', () => {
  for (const ambiguous of ['Kubernetes?', 'Help', 'Thoughts?', 'Check this']) {
    const res = routeReasoning({ message: ambiguous });
    assert.equal(res.mode, 'standard', `Expected low-confidence fallback for "${ambiguous}"`);
    assert.equal(res.fallbackReason, 'low_confidence');
  }

  const retryAfterEmpty = routeReasoning({
    message: '',
    kind: 'retry',
    history: [{ role: 'user', content: 'Write a Python program to sort numbers' }],
    previousJob: { mode: 'standard', status: 'failed', error_code: 'empty_response' },
  });
  assert.equal(retryAfterEmpty.mode, 'deep');
  assert.equal(retryAfterEmpty.escalated, true);

  const retryAfterTimeout = routeReasoning({
    message: '',
    kind: 'retry',
    history: [{ role: 'user', content: 'Solve a complex multi-step mathematical proof' }],
    previousJob: { mode: 'deep', status: 'failed', error_code: 'timeout' },
  });
  assert.equal(retryAfterTimeout.mode, 'standard');
  assert.equal(retryAfterTimeout.escalationReason, 'timeout_guard');
});

test('legacy reasoning dropdown remains removed', () => {
  const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
  const appJs = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');
  const css = readFileSync(new URL('../web/styles.css', import.meta.url), 'utf8');
  const clientJs = readFileSync(new URL('../cloud/client.js', import.meta.url), 'utf8');

  assert(!/id=["']mode["']/.test(html), 'index.html must not contain #mode dropdown');
  assert(!/Thinking mode|Response mode/i.test(html), 'index.html must not contain mode selector labels');
  assert(!/\.mode-select/.test(css), 'styles.css must not contain .mode-select');
  assert(!/\$\(["']mode["']\)/.test(appJs), 'app.js must not reference $("mode")');
  assert(!/by\(["']mode["']\)/.test(clientJs), 'client.js must not reference by("mode")');
});

test('manual thinking effort maps to supported modes, preserving auto and continuation', () => {
  const hard = { message: 'Prove √2 is irrational' };
  assert.deepEqual(routeReasoning({...hard, requestedEffort:'auto'}), routeReasoning(hard));
  for (const [effort, mode, think, budget] of [
    ['low','fast',false,480], ['medium','standard',true,680], ['high','deep',true,720]
  ]) {
    for (const kind of ['chat','retry']) {
      const result = routeReasoning({...hard, kind, requestedEffort:effort});
      assert.equal(result.mode,mode);
      assert.equal(result.think,think);
      assert.equal(result.numPredict,budget);
      assert.ok(result.signals.includes('manual_effort'));
    }
  }
  assert.equal(routeReasoning({message:'Hi',requestedEffort:'high'}).mode,'deep');
  assert.equal(routeReasoning({...hard,kind:'continue',requestedEffort:'high'}).think,false);
  assert.equal(routeReasoning({...hard,kind:'summary',requestedEffort:'low'}).mode,'standard');
  assert.deepEqual(routeReasoning({...hard,requestedEffort:'extra-high'}),routeReasoning(hard));
});
test('automatic routing stays default and preserves explicit effort forwarding when supplied', () => {
  const appJs = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');
  const edge = readFileSync(new URL('../supabase/functions/workspace/index.ts', import.meta.url), 'utf8');
  assert.match(appJs, /normalizeSelection\(model \|\| "auto", aliases\)/);
  assert.match(appJs, /const generationEffort = snapshotEffort\(\);[^]*?const modelConfig = effortPayload\(generationEffort\);[^]*?\.\.\.modelConfig,/);
  const source = appJs.match(/function effortPayload\([^]*?\n\}/)[0];
  const payload = Function(source + '\nreturn effortPayload;')();
  for (const choice of ['auto', 'instant', 'medium', 'high', 'extra_high']) {
    const result = JSON.parse(JSON.stringify(payload(choice, {model:'auto'})));
    assert.deepEqual(result, choice === 'auto' ? {model:'auto'} : {model:'auto', thinking_effort:choice});
  }
  assert.match(edge, /requestedEffort: vision \|\| skipThinking \? undefined : b\.thinking_effort/);
  assert.match(edge, /invalid_thinking_effort/);
});
