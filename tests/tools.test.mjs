import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { transformSync } from 'esbuild';
import PDFDocument from 'pdfkit';
import * as pdfjsLib from 'pdfjs-dist/legacy/build/pdf.mjs';
import { PGlite } from '@electric-sql/pglite';
import { vector } from '@electric-sql/pglite-pgvector';

const root = path.resolve(import.meta.dirname, '..');

function loadTsModule(relPath, rewrittenImports = {}) {
  let src = readFileSync(path.join(root, relPath), 'utf8');
  for (const [from, to] of Object.entries(rewrittenImports)) {
    src = src.replaceAll(from, to);
  }
  const { code } = transformSync(src, { loader: 'ts', format: 'esm' });
  return import('data:text/javascript;base64,' + Buffer.from(code, 'utf8').toString('base64'));
}

// Compile pdf.ts first, then wire tools.ts to import the compiled pdf.ts URL dynamically.
const pdfSrc = readFileSync(path.join(root, 'supabase/functions/workspace/pdf.ts'), 'utf8');
const { code: pdfJs } = transformSync(pdfSrc, { loader: 'ts', format: 'esm' });
const pdfModuleUrl = 'data:text/javascript;base64,' + Buffer.from(pdfJs, 'utf8').toString('base64');
const pdfMod = await import(pdfModuleUrl);

const toolsSrc = readFileSync(path.join(root, 'supabase/functions/workspace/tools.ts'), 'utf8')
  .replace('from "./pdf.ts"', `from "${pdfModuleUrl}"`);
const { code: toolsJs } = transformSync(toolsSrc, { loader: 'ts', format: 'esm' });
const toolsMod = await import('data:text/javascript;base64,' + Buffer.from(toolsJs, 'utf8').toString('base64'));

const readFontFile = async (filename) => {
  return new Uint8Array(readFileSync(path.join(root, 'supabase/functions/workspace/fonts', filename)));
};

async function extractPdfTextWithPdfJs(bytes) {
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

test('tool registry lists implemented generate_pdf plus future format descriptors and detects intents cleanly', () => {
  const enabledTools = toolsMod.listEnabledOllamaTools();
  assert.equal(enabledTools.length, 1);
  assert.equal(enabledTools[0].function.name, 'generate_pdf');

  for (const planned of ['generate_docx', 'generate_xlsx', 'generate_pptx', 'generate_csv', 'generate_txt', 'generate_markdown', 'generate_json']) {
    assert.equal(toolsMod.TOOL_REGISTRY[planned].enabled, false);
    assert.equal(toolsMod.TOOL_REGISTRY[planned].status, 'planned');
  }

  assert.equal(toolsMod.analyzeToolRequest('Give me a sample PDF file for testing.').toolName, 'generate_pdf');
  assert.equal(toolsMod.analyzeToolRequest('Create a two-page company report with a sales table.').toolName, 'generate_pdf');
  assert.equal(toolsMod.analyzeToolRequest('Create a two-page company report PDF with a sales table.').toolName, 'generate_pdf');
  assert.equal(toolsMod.analyzeToolRequest('What is the capital of France?').wantsFile, false);
  assert.equal(toolsMod.analyzeToolRequest('Generate a PDF in Tamil and English').toolName, 'generate_pdf');
  assert.equal(toolsMod.analyzeToolRequest('Analyze this uploaded PDF file please').wantsFile, false);

  const unsupported = toolsMod.analyzeToolRequest('Create an Excel .xlsx file with monthly expenses');
  assert.equal(unsupported.wantsFile, true);
  assert.equal(unsupported.unsupportedFormat, 'xlsx');
});

test('argument validator sanitizes filenames, enforces schema limits, and extracts native/XML/JSON tool calls', () => {
  assert.equal(toolsMod.sanitizePdfFilename('../../../etc/passwd'), 'etc-passwd.pdf');
  assert.equal(toolsMod.sanitizePdfFilename('..hidden_report..'), 'hidden-report.pdf');
  assert.equal(toolsMod.sanitizePdfFilename('', 'Quarterly Revenue'), 'quarterly-revenue.pdf');

  assert.throws(() => toolsMod.validateGeneratePdfArgs({ title: '', sections: [] }), /title/);
  assert.throws(() => toolsMod.validateGeneratePdfArgs({ title: 'Empty Doc', sections: [] }), /content section/);

  const hugeParagraphs = Array.from({ length: 20 }, () => 'x'.repeat(7000));
  assert.throws(() => toolsMod.validateGeneratePdfArgs({
    title: 'Too Large',
    sections: [{ paragraphs: hugeParagraphs }]
  }), /safety limit/);

  const native = toolsMod.extractToolCallsFromModelOutput([
    { function: { name: 'generate_pdf', arguments: JSON.stringify({ title: 'Native', sections: [{ paragraphs: ['Hello'] }] }) } }
  ], '');
  assert.equal(native.length, 1);
  assert.equal(native[0].name, 'generate_pdf');

  const xml = toolsMod.extractToolCallsFromModelOutput([], '<think>planning</think>\n<tool_call>\n{"name": "generate_pdf", "arguments": {"title": "XMLFallback", "sections": [{"paragraphs": ["Body"]}]}}\n</tool_call>');
  assert.equal(xml.length, 1);
  assert.equal(xml[0].arguments.title, 'XMLFallback');

  const rawJson = toolsMod.extractToolCallsFromModelOutput([], '{"title": "DirectSchema", "sections": [{"paragraphs": ["Content"]}]}');
  assert.equal(rawJson.length, 1);
  assert.equal(rawJson[0].name, 'generate_pdf');
});

test('generate_pdf creates valid multi-page PDFs with tables, math, and Tamil+English selectable text', async () => {
  // Multi-page sales report + large table forcing page break
  const tableRows = Array.from({ length: 34 }, (_, i) => [
    `Q${(i % 4) + 1} Region ${i + 1}`,
    String(120 + i * 7),
    `$${(14500 + i * 850).toLocaleString('en-US')}`,
    `${(8.2 + (i % 5) * 1.4).toFixed(1)}%`
  ]);

  const reportRes = await toolsMod.executeRegisteredTool({
    name: 'generate_pdf',
    arguments: {
      title: 'Annual Company Sales & Math Report',
      subtitle: 'Prepared by ThinkFrame AI',
      filename: 'company-report.pdf',
      layout: { page_size: 'A4', orientation: 'portrait', show_page_numbers: true },
      sections: [
        {
          heading: '1. Executive Summary',
          paragraphs: ['Quarterly revenue increased steadily across all operating regions while unit margins stayed above target.'],
          bullets: ['North region grew 14.2% YoY', 'Operating cost per unit decreased by $4.50'],
          math: [
            { label: 'Unit Production Rate', expression: '\\frac{240}{6 \\times 8} = 5', result: '5 units / machine / hour' },
            { label: 'Scaled Output Formula', expression: '10 \\times 12 \\times 5 = 600' }
          ]
        },
        {
          heading: '2. Regional Sales Breakdown',
          table: {
            headers: ['Quarter & Region', 'Units Sold', 'Revenue', 'YoY Growth'],
            rows: tableRows
          }
        },
        {
          heading: '3. தமிழ் மற்றும் ஆங்கிலம் (Bilingual Notice)',
          paragraphs: ['வணக்கம்! இந்த அறிக்கை தமிழ் மற்றும் ஆங்கிலம் ஆகிய இரு மொழிகளிலும் உருவாக்கப்பட்டது.'],
          numbered: ['முதல் படி: தரவு சரிபார்ப்பு (Step 1: Data Verification)', 'இரண்டாவது படி: இறுதி ஒப்புதல் (Step 2: Approval)']
        }
      ]
    }
  }, { PDFDocument, readFontFile });

  assert.ok(reportRes.pageCount >= 2, `Expected multi-page report (>=2 pages), got ${reportRes.pageCount}`);
  assert.ok(reportRes.sizeBytes > 5000);
  assert.match(reportRes.sha256, /^[0-9a-f]{64}$/);
  assert.equal(Buffer.from(reportRes.bytes.subarray(0, 7)).toString('ascii'), '%PDF-1.');

  const extracted = await extractPdfTextWithPdfJs(reportRes.bytes);
  assert.equal(extracted.numPages, reportRes.pageCount);
  assert.ok(extracted.text.includes('Annual Company Sales'), 'Title text must be selectable');
  assert.ok(extracted.text.includes('Region 34'), 'Final table row must be extracted across pages');
  assert.ok(extracted.text.includes('Page 1 of ' + reportRes.pageCount), 'Page numbering missing');
  assert.ok(extracted.text.includes('Page 2 of ' + reportRes.pageCount), 'Page 2 footer missing');
  assert.ok(extracted.text.includes('240') && extracted.text.includes('600'), 'Math content missing');
  assert.ok(/[\u0B80-\u0BFF]/.test(extracted.text), 'Tamil Unicode glyphs must be selectable in PDF');
});

test('PostgreSQL artifacts RLS, quotas, atomic message binding, and deletion enforce strict user isolation', async () => {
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

    const [alice, bob] = [crypto.randomUUID(), crypto.randomUUID()];
    for (const u of [alice, bob]) await db.query('insert into auth.users values($1)', [u]);
    const login = async (uid) => {
      await db.exec('reset role');
      await db.query("select set_config('request.jwt.claim.sub',$1,false)", [uid]);
      await db.exec('set role authenticated');
    };
    const scalar = async (q, args = []) => Object.values((await db.query(q, args)).rows[0])[0];

    await login(alice);
    const chatId = await scalar("insert into conversations(title) values('PDF Chat') returning id");
    const ticket = await scalar("select direct_acquire_slot('chat', null, 60, 12)");
    const job = await scalar("select direct_submit('chat', $1, 'tfm-8b:latest', 'Create PDF', null, 'fast')", [chatId]);

    const artId = crypto.randomUUID();
    const storagePath = `${alice}/${artId}/sample.pdf`;
    await db.query("insert into storage.objects values('workspace-artifacts', $1)", [storagePath]);
    const reg = await scalar(`select direct_register_artifact($1,$2,$3,'generate_pdf','pdf','sample.pdf','application/pdf',$4,2450,1,$5,'{"title":"Sample"}'::jsonb,45,12)`, [
      artId, chatId, job.id, storagePath, 'a'.repeat(64)
    ]);
    assert.equal(reg.filename, 'sample.pdf');
    assert.equal(reg.page_count, 1);

    const msgId = await scalar("select direct_complete($1,$2,'Created sample.pdf','{}'::jsonb,true,'[]'::jsonb,null,false,$3)", [
      job.id, job.lease, [artId]
    ]);
    await scalar('select direct_release_slot($1)', [ticket]);
    assert.ok(msgId);
    assert.equal(await scalar('select message_id from public.artifacts where id = $1', [artId]), msgId);

    // Cross-user isolation checks for Bob
    await login(bob);
    assert.equal(await scalar('select count(*)::int from public.artifacts'), 0);
    assert.equal(await scalar('select count(*)::int from public.tool_executions'), 0);
    assert.equal(await scalar('select count(*)::int from storage.objects'), 0);
    await assert.rejects(db.query('select direct_delete_artifact($1)', [artId]), /Artifact unavailable/);

    // Direct storage upload spoofing another user's prefix must fail RLS
    await assert.rejects(db.query("insert into storage.objects values('workspace-artifacts', $1)", [`${alice}/spoof/hack.pdf`]));

    // Quota check back on Alice: attempting to register an artifact pushing past 50 MiB fails.
    await login(alice);
    // Insert synthetic valid artifacts near quota using service setup, then test rejection.
    await db.exec('reset role');
    for (let i = 0; i < 5; i++) {
      const aid = crypto.randomUUID();
      await db.query(`insert into public.artifacts(id,owner_id,conversation_id,tool_name,format,filename,mime_type,storage_path,size_bytes,sha256,status)
        values($1,$2,$3,'generate_pdf','pdf',$4,'application/pdf',$5,10400000,$6,'ready')`, [
        aid, alice, chatId, `bulk-${i}.pdf`, `${alice}/${aid}/bulk-${i}.pdf`, 'b'.repeat(64)
      ]);
    }
    await login(alice);
    const overId = crypto.randomUUID();
    await assert.rejects(
      db.query(`select direct_register_artifact($1,$2,null,'generate_pdf','pdf','over.pdf','application/pdf',$3,1000000,1,$4,'{}'::jsonb)`, [
        overId, chatId, `${alice}/${overId}/over.pdf`, 'c'.repeat(64)
      ]),
      /Storage quota exceeded/
    );

    // Alice deletes her own artifact cleanly
    const del = await scalar('select direct_delete_artifact($1)', [artId]);
    assert.equal(del.storage_path, storagePath);
  } finally {
    await db.close();
  }
});
