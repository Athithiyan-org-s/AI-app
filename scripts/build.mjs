import { build } from 'esbuild';
import { existsSync } from 'node:fs';
import { cp, mkdir, readFile, writeFile } from 'node:fs/promises';
import { ensureVendorAssets } from './vendor.mjs';

if (existsSync('node_modules/katex/dist') && existsSync('node_modules/prismjs')) {
  await ensureVendorAssets();
}

const rawUrl = process.env.SUPABASE_URL || process.env.NEXT_PUBLIC_SUPABASE_URL || process.env.VITE_SUPABASE_URL || 'http://127.0.0.1:54321';
const url = new URL(rawUrl);
const key = process.env.SUPABASE_PUBLISHABLE_KEY
  || process.env.SUPABASE_ANON_KEY
  || process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY
  || process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY
  || '';

if (!key) throw Error('Set SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY) for the frontend build.');
if (key.startsWith('sb_secret_')) throw Error('Refusing to embed a Supabase secret key in the client bundle.');
if (key.startsWith('eyJ')) {
  try {
    const payload = JSON.parse(Buffer.from(key.split('.')[1], 'base64url').toString('utf8'));
    if (payload?.role === 'service_role') throw Error('Refusing to embed a service_role JWT in the client bundle.');
  } catch (err) {
    if (err.message.includes('Refusing')) throw err;
  }
}
if (url.protocol !== 'https:' && !['localhost', '127.0.0.1'].includes(url.hostname)) {
  throw Error('Remote Supabase requires HTTPS');
}

await mkdir('dist', { recursive: true });
await cp('web', 'dist', { recursive: true });
await build({
  entryPoints: ['cloud/client.js'],
  bundle: true,
  minify: true,
  format: 'iife',
  outfile: 'dist/cloud.js',
  define: {
    CLOUD_URL: JSON.stringify(url.origin),
    CLOUD_KEY: JSON.stringify(key),
    GOOGLE_ENABLED: JSON.stringify(process.env.GOOGLE_AUTH_ENABLED === 'true'),
  },
});

const html = (await readFile('web/index.html', 'utf8'))
  .replace('<script src="/app.js" defer></script>', '<script src="/cloud.js" defer></script>')
  .replace('<div class="shell">', '<div class="shell" hidden>');
await writeFile('dist/index.html', html);
