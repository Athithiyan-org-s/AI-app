import { build } from 'esbuild';
import { cp, mkdir, readFile, writeFile } from 'node:fs/promises';
const url=new URL(process.env.SUPABASE_URL || 'http://127.0.0.1:54321');
const key=process.env.SUPABASE_PUBLISHABLE_KEY;
if (!key?.startsWith('sb_publishable_')) throw Error('Set SUPABASE_PUBLISHABLE_KEY to a publishable key');
if(url.protocol!=='https:' && !['localhost','127.0.0.1'].includes(url.hostname)) throw Error('Remote Supabase requires HTTPS');
await mkdir('dist',{recursive:true});
await cp('web','dist',{recursive:true});
await build({entryPoints:['cloud/client.js'],bundle:true,minify:true,format:'iife',outfile:'dist/cloud.js',define:{
 CLOUD_URL:JSON.stringify(url.origin),CLOUD_KEY:JSON.stringify(key),GOOGLE_ENABLED:JSON.stringify(process.env.GOOGLE_AUTH_ENABLED==='true')
}});
const html=(await readFile('web/index.html','utf8')).replace('<script src="/app.js" defer></script>','<script src="/cloud.js" defer></script>').replace('<div class="shell">','<div class="shell" hidden>');
await writeFile('dist/index.html',html);
