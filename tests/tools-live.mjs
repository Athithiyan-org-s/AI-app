// Live end-to-end Phase 8 acceptance tests against local Supabase, Storage, Edge Functions, and TFM-8B via Ollama/ngrok.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { createClient } from '@supabase/supabase-js';
import * as pdfjsLib from 'pdfjs-dist/legacy/build/pdf.mjs';

const status = JSON.parse(
  execFileSync(process.platform === 'win32' ? 'npx.cmd' : 'npx', ['--no-install', 'supabase', 'status', '-o', 'json'], {
    encoding: 'utf8',
    shell: process.platform === 'win32',
  })
);
const url = status.API_URL;
assert(['localhost', '127.0.0.1'].includes(new URL(url).hostname));
const pub = status.PUBLISHABLE_KEY || status.ANON_KEY;
const options = { auth: { persistSession: false, autoRefreshToken: false, detectSessionInUrl: false } };
const client = () => createClient(url, pub, options);
const admin = createClient(url, status.SECRET_KEY || status.SERVICE_ROLE_KEY, options);

const artifactOutDir = path.resolve(
  'C:/Users/Asus/.gemini/antigravity/brain/411e5418-dbe7-423a-b739-de82d6c64bc9/scratch/phase8_pdfs'
);
mkdirSync(artifactOutDir, { recursive: true });

function ok(r) {
  if (r.error) throw new Error(r.error.message);
  return r.data;
}

async function createVerifiedUser() {
  const db = client();
  const password = crypto.randomUUID() + 'Aa1!';
  const email = crypto.randomUUID() + '@example.org';
  const signup = ok(await db.auth.signUp({ email, password }));
  if (!signup.session) {
    ok(await admin.auth.admin.updateUserById(signup.user.id, { email_confirm: true }));
  }
  const session = ok(await db.auth.signInWithPassword({ email, password }));
  return { db, email, id: session.user.id };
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

async function readNdjsonStream(res) {
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  const events = [];
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split('\n');
    buf = lines.pop() || '';
    for (const line of lines) {
      if (line.trim()) events.push(JSON.parse(line));
    }
  }
  buf += dec.decode();
  if (buf.trim()) events.push(JSON.parse(buf));
  return events;
}

async function extractPdf(bytes) {
  const task = pdfjsLib.getDocument({
    data: new Uint8Array(bytes),
    verbosity: pdfjsLib.VerbosityLevel.ERRORS,
    disableWorker: true,
    useSystemFonts: false,
  });
  const pdf = await task.promise;
  let fullText = '';
  for (let p = 1; p <= pdf.numPages; p++) {
    const page = await pdf.getPage(p);
    const tc = await page.getTextContent();
    fullText += tc.items.map(it => it.str + (it.hasEOL ? '\n' : ' ')).join('') + '\n';
  }
  return { numPages: pdf.numPages, text: fullText.replace(/ {2,}/g, ' ') };
}

const alice = await createVerifiedUser();
const bob = await createVerifiedUser();

try {
  // 1. Verify worker-free capabilities catalog & ready model discovery
  const toolsRes = await callWorkspace(alice.db, { action: 'tools' });
  assert.equal(toolsRes.status, 200);
  const toolsPayload = await toolsRes.json();
  assert.ok(toolsPayload.data.some(t => t.name === 'generate_pdf' && t.enabled));

  const modelsRes = await callWorkspace(alice.db, { action: 'models' });
  assert.equal(modelsRes.status, 200);
  const modelsJson = await modelsRes.json();
  assert.equal(modelsJson.data.execution, 'direct');
  const model = modelsJson.data.default_model || 'tfm-8b:latest';

  const prompts = [
    { key: 'sample', text: 'Give me a sample PDF file for testing.', minPages: 1 },
    { key: 'company-report', text: 'Create a two-page company report with a sales table.', minPages: 2 },
    { key: 'fractions', text: 'Generate a PDF explaining mathematical fractions.', minPages: 1 },
    { key: 'python-interview', text: 'Create a PDF containing five Python interview questions.', minPages: 1 },
    { key: 'tamil-english', text: 'Generate a PDF in Tamil and English.', minPages: 1 },
  ];

  const generatedArtifacts = [];
  const metricsReport = [];

  for (const p of prompts) {
    const conv = ok(await alice.db.from('conversations').insert({ title: p.key }).select('id').single());
    console.log(`\n[Running ${p.key}] "${p.text}"`);
    const res = await callWorkspace(alice.db, {
      action: 'chat',
      chat_id: conv.id,
      model,
      message: p.text,
      stream: true,
    });
    assert.equal(res.status, 200);
    const events = await readNdjsonStream(res);
    const errorEv = events.find(e => e.type === 'error');
    assert.ok(!errorEv, `Unexpected stream error on ${p.key}: ${JSON.stringify(errorEv)}`);
    assert.ok(events.some(e => e.type === 'done'), `${p.key} did not emit done`);

    const toolStates = events.filter(e => e.type === 'tool_status').map(e => e.state);
    assert.ok(toolStates.includes('generating') && toolStates.includes('saving'), `${p.key} missing expected tool states: ${toolStates}`);

    const artEv = events.find(e => e.type === 'artifact');
    assert.ok(artEv?.artifact?.id, `${p.key} did not emit artifact`);
    const art = artEv.artifact;
    const statsEv = [...events].reverse().find(e => e.type === 'stats')?.stats || {};

    // Verify persistence in DB after completion (simulates page reload)
    const persistedMsgs = ok(await alice.db.from('messages').select('id,role,content').eq('conversation_id', conv.id).order('created_at'));
    const persistedArts = ok(await alice.db.from('artifacts').select('*').eq('conversation_id', conv.id));
    assert.equal(persistedArts.length, 1);
    assert.equal(persistedArts[0].id, art.id);
    assert.ok(persistedArts[0].message_id, 'artifact must bind to saved assistant message');
    assert.equal(persistedMsgs[persistedMsgs.length - 1].id, persistedArts[0].message_id);

    // Download genuine binary PDF via authenticated Edge action
    const dlRes = await callWorkspace(alice.db, { action: 'artifact_download', artifact_id: art.id });
    assert.equal(dlRes.status, 200);
    assert.equal(dlRes.headers.get('content-type'), 'application/pdf');
    const pdfBytes = new Uint8Array(await dlRes.arrayBuffer());
    assert.equal(Buffer.from(pdfBytes.subarray(0, 7)).toString('ascii'), '%PDF-1.');
    assert.equal(pdfBytes.byteLength, art.size_bytes);

    // Also download via Supabase Storage API directly
    const blob = ok(await alice.db.storage.from('workspace-artifacts').download(art.storage_path));
    assert.equal(blob.size, art.size_bytes);

    // Save PDF copy for inspection & verify selectable text via pdfjs-dist
    const outPath = path.join(artifactOutDir, `${p.key}-${art.filename}`);
    writeFileSync(outPath, pdfBytes);
    const parsedPdf = await extractPdf(pdfBytes);
    assert.equal(parsedPdf.numPages, art.page_count);
    assert.ok(parsedPdf.numPages >= p.minPages, `${p.key}: expected >= ${p.minPages} pages, got ${parsedPdf.numPages}`);

    if (p.key === 'tamil-english') {
      assert.ok(/[\u0B80-\u0BFF]/.test(parsedPdf.text), 'Tamil+English PDF must contain selectable Tamil script');
      assert.ok(/[A-Za-z]{3,}/.test(parsedPdf.text), 'Tamil+English PDF must contain selectable English script');
    }
    if (p.key === 'fractions') {
      assert.match(parsedPdf.text, /fraction/i);
    }
    if (p.key === 'python-interview') {
      assert.match(parsedPdf.text, /python/i);
    }

    generatedArtifacts.push({ key: p.key, convId: conv.id, artifact: art, outPath, extractedSnippet: parsedPdf.text.slice(0, 220) });
    metricsReport.push({
      prompt: p.key,
      filename: art.filename,
      pages: art.page_count,
      size_bytes: art.size_bytes,
      load_ms: statsEv.load_duration_ms,
      prompt_eval_ms: statsEv.prompt_eval_duration_ms,
      ttft_ms: statsEv.ttft_ms,
      generation_ms: statsEv.generation_ms,
      render_ms: statsEv.render_ms,
      upload_ms: statsEv.upload_ms,
      total_ms: statsEv.total_ms,
    });
    console.log(`[Passed ${p.key}] file=${art.filename} pages=${art.page_count} size=${art.size_bytes}B render=${statsEv.render_ms}ms upload=${statsEv.upload_ms}ms total=${statsEv.total_ms}ms`);
  }

  // 2. Verify unsupported format refuses gracefully without faking an artifact
  const unsupConv = ok(await alice.db.from('conversations').insert({ title: 'unsupported-xlsx' }).select('id').single());
  const unsupRes = await callWorkspace(alice.db, {
    action: 'chat',
    chat_id: unsupConv.id,
    model,
    message: 'Create a Microsoft Excel .xlsx spreadsheet with quarterly sales.',
    stream: true,
  });
  assert.equal(unsupRes.status, 200);
  const unsupEvents = await readNdjsonStream(unsupRes);
  assert.ok(!unsupEvents.some(e => e.type === 'artifact'), 'Unsupported format must not create artifact');
  assert.ok(unsupEvents.some(e => e.type === 'done'));

  // 3. Verify normal non-tool chat streaming still works
  const chatConv = ok(await alice.db.from('conversations').insert({ title: 'plain-chat' }).select('id').single());
  const chatRes = await callWorkspace(alice.db, {
    action: 'chat',
    chat_id: chatConv.id,
    model,
    message: 'What is 17 + 25?',
    stream: true,
  });
  assert.equal(chatRes.status, 200);
  const chatEvents = await readNdjsonStream(chatRes);
  assert.ok(chatEvents.some(e => e.type === 'delta'));
  assert.ok(chatEvents.some(e => e.type === 'done'));
  const answerText = chatEvents.filter(e => e.type === 'delta').map(e => e.text).join('');
  assert.ok(answerText.includes('42'), `Expected 42 in answer, got: ${answerText}`);

  // 4. Verify cross-user isolation (Bob cannot read, signed-URL, download, or delete Alice's artifacts)
  const targetArt = generatedArtifacts[0].artifact;
  assert.equal(ok(await bob.db.from('artifacts').select('id').eq('id', targetArt.id)).length, 0);
  const bobDlEdge = await callWorkspace(bob.db, { action: 'artifact_download', artifact_id: targetArt.id });
  assert.equal(bobDlEdge.status, 404);
  const bobUrlEdge = await callWorkspace(bob.db, { action: 'artifact_url', artifact_id: targetArt.id });
  assert.equal(bobUrlEdge.status, 404);
  const bobDelEdge = await callWorkspace(bob.db, { action: 'artifact_delete', artifact_id: targetArt.id });
  assert.equal(bobDelEdge.status, 404);
  const bobStorageDl = await bob.db.storage.from('workspace-artifacts').download(targetArt.storage_path);
  assert.ok(bobStorageDl.error, 'Bob storage download must fail RLS');

  // 5. Verify generated PDF can be uploaded back into Document library for PDF text extraction + embeddings!
  const samplePdfDownload = await callWorkspace(alice.db, { action: 'artifact_download', artifact_id: generatedArtifacts[2].artifact.id });
  const samplePdfBlob = new Blob([await samplePdfDownload.arrayBuffer()], { type: 'application/pdf' });
  const att = ok(await alice.db.from('attachments').insert({ name: 'fractions-reupload.pdf', bytes: samplePdfBlob.size }).select('id').single());
  ok(await alice.db.storage.from('workspace-files').upload(`${alice.id}/${att.id}`, samplePdfBlob, { contentType: 'application/pdf' }));
  const docRes = await callWorkspace(alice.db, { action: 'document', attachment: att.id, model });
  assert.equal(docRes.status, 200, 'Re-uploaded generated PDF must index cleanly via documents/unpdf + embed');
  const docJson = await docRes.json();
  assert.equal(docJson.data.status, 'ready');
  assert.ok(docJson.data.chunks >= 1);
  assert.equal(docJson.data.dimensions, 768);

  // 6. Verify Alice can delete an artifact cleanly
  const delRes = await callWorkspace(alice.db, { action: 'artifact_delete', artifact_id: targetArt.id });
  assert.equal(delRes.status, 200);
  const afterDel = await callWorkspace(alice.db, { action: 'artifact_download', artifact_id: targetArt.id });
  assert.equal(afterDel.status, 404);

  console.log('\n=== PHASE 8 LIVE TELEMETRY SUMMARY ===');
  console.table(metricsReport);
  console.log('ALL LIVE ACCEPTANCE CHECKS PASSED.');
} finally {
  await admin.auth.admin.deleteUser(alice.id).catch(() => {});
  await admin.auth.admin.deleteUser(bob.id).catch(() => {});
}
