import { build } from 'esbuild';
import { cp, mkdir, readdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join } from 'node:path';

export async function ensureVendorAssets() {
  if (!existsSync('node_modules/katex/dist') || !existsSync('node_modules/prismjs')) {
    throw new Error('Install npm dependencies first (`npm ci`) so local KaTeX and PrismJS assets exist.');
  }

  if (existsSync('node_modules/dejavu-fonts-ttf/ttf') && existsSync('node_modules/@expo-google-fonts/noto-sans-tamil')) {
    const fontsOut = 'supabase/functions/workspace/fonts';
    await mkdir(fontsOut, { recursive: true });
    await cp('node_modules/dejavu-fonts-ttf/ttf/DejaVuSans.ttf', join(fontsOut, 'DejaVuSans.ttf'));
    await cp('node_modules/dejavu-fonts-ttf/ttf/DejaVuSans-Bold.ttf', join(fontsOut, 'DejaVuSans-Bold.ttf'));
    await cp('node_modules/dejavu-fonts-ttf/ttf/DejaVuSansMono.ttf', join(fontsOut, 'DejaVuSansMono.ttf'));
    await cp('node_modules/@expo-google-fonts/noto-sans-tamil/400Regular/NotoSansTamil_400Regular.ttf', join(fontsOut, 'NotoSansTamil_400Regular.ttf'));
    await cp('node_modules/@expo-google-fonts/noto-sans-tamil/700Bold/NotoSansTamil_700Bold.ttf', join(fontsOut, 'NotoSansTamil_700Bold.ttf'));
  }

  const katexDir = 'web/vendor/katex';
  const fontsDir = join(katexDir, 'fonts');
  await mkdir(fontsDir, { recursive: true });
  await cp('node_modules/katex/dist/katex.min.js', join(katexDir, 'katex.min.js'));
  await cp('node_modules/katex/dist/katex.min.css', join(katexDir, 'katex.min.css'));

  for (const file of await readdir('node_modules/katex/dist/fonts')) {
    if (file.endsWith('.woff2')) {
      await cp(join('node_modules/katex/dist/fonts', file), join(fontsDir, file));
    }
  }

  const prismEntry = `
import Prism from 'prismjs';
globalThis.Prism = Prism;
import 'prismjs/components/prism-markup';
import 'prismjs/components/prism-css';
import 'prismjs/components/prism-clike';
import 'prismjs/components/prism-javascript';
import 'prismjs/components/prism-typescript';
import 'prismjs/components/prism-python';
import 'prismjs/components/prism-c';
import 'prismjs/components/prism-cpp';
import 'prismjs/components/prism-java';
import 'prismjs/components/prism-sql';
import 'prismjs/components/prism-json';
import 'prismjs/components/prism-bash';
import 'prismjs/components/prism-powershell';
globalThis.ThinkFramePrism = Prism;
`;

  await build({
    stdin: {
      contents: prismEntry,
      resolveDir: process.cwd(),
      loader: 'js',
    },
    banner: { js: 'globalThis.Prism=Object.assign(globalThis.Prism||{},{manual:true});' },
    bundle: true,
    minify: true,
    format: 'iife',
    outfile: 'web/vendor/prism.min.js',
  });
}

if (import.meta.url === `file://${process.argv[1].replace(/\\/g, '/')}` || process.argv[1]?.endsWith('vendor.mjs')) {
  await ensureVendorAssets();
}
