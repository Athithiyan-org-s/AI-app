import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const root = path.resolve(import.meta.dirname, '..');

function makeMockDom() {
  class MockNode {
    constructor(nodeType = 1, nodeName = 'DIV') {
      this.nodeType = nodeType;
      this.nodeName = nodeName.toUpperCase();
      this.tagName = this.nodeName;
      this.childNodes = [];
      this.children = [];
      this.className = '';
      this.style = {};
      this.attributes = new Map();
      this.listeners = new Map();
      this._text = '';
      this._html = '';
      this.classList = {
        add: (...names) => {
          const set = new Set(this.className.split(/\s+/).filter(Boolean));
          for (const n of names) set.add(n);
          this.className = [...set].join(' ');
        },
        remove: (...names) => {
          const rm = new Set(names);
          this.className = this.className.split(/\s+/).filter(Boolean).filter(c => !rm.has(c)).join(' ');
        },
        contains: name => this.className.split(/\s+/).filter(Boolean).includes(name)
      };
    }

    setAttribute(k, v) {
      this.attributes.set(String(k), String(v));
      if (k === 'class') this.className = String(v);
    }

    getAttribute(k) {
      return this.attributes.get(String(k)) ?? null;
    }

    append(...nodes) {
      for (const n of nodes) {
        if (n === null || n === undefined) continue;
        if (n.nodeType === 11) {
          this.append(...n.childNodes);
          n.childNodes = [];
          n.children = [];
          continue;
        }
        const item = typeof n === 'string' ? makeText(n) : n;
        this.childNodes.push(item);
        if (item.nodeType === 1) this.children.push(item);
      }
    }

    appendChild(node) {
      this.append(node);
      return node;
    }

    replaceChildren(...nodes) {
      this.childNodes = [];
      this.children = [];
      this._html = '';
      this.append(...nodes);
    }

    addEventListener(type, fn) {
      const list = this.listeners.get(type) || [];
      list.push(fn);
      this.listeners.set(type, list);
    }

    click() {
      for (const fn of this.listeners.get('click') || []) fn();
    }

    set innerHTML(val) {
      this._html = String(val);
      this.childNodes = [];
      this.children = [];
    }

    get innerHTML() {
      return this._html || this.childNodes.map(c => c.outerHTML || c.textContent).join('');
    }

    set textContent(val) {
      this._text = String(val);
      this.childNodes = [];
      this.children = [];
    }

    get textContent() {
      if (this.childNodes.length) return this.childNodes.map(c => c.textContent).join('');
      if (this._html) return this._html.replace(/<[^>]+>/g, '');
      return this._text;
    }

    get outerHTML() {
      const tag = this.tagName.toLowerCase();
      const cls = this.className ? ` class="${this.className}"` : '';
      return `<${tag}${cls}>${this.innerHTML || this.textContent}</${tag}>`;
    }
  }

  function makeText(text) {
    const t = new MockNode(3, '#text');
    t._text = String(text);
    return t;
  }

  const document = {
    compatMode: 'CSS1Compat',
    createElement: tag => new MockNode(1, tag),
    createElementNS: (_ns, tag) => new MockNode(1, tag),
    createDocumentFragment: () => new MockNode(11, '#fragment'),
    createTextNode: text => makeText(text),
    getElementsByTagName: () => []
  };

  return { MockNode, document };
}

function loadMarkdownSandbox() {
  const { MockNode, document } = makeMockDom();
  const katexSrc = fs.readFileSync(path.join(root, 'web/vendor/katex/katex.min.js'), 'utf8');
  const prismSrc = fs.readFileSync(path.join(root, 'web/vendor/prism.min.js'), 'utf8');
  const mdSrc = fs.readFileSync(path.join(root, 'web/markdown.js'), 'utf8');

  const sandbox = {
    window: null,
    globalThis: null,
    document,
    Element: MockNode,
    Node: MockNode,
    console,
    setTimeout,
    clearTimeout,
    URL
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(katexSrc, sandbox);
  vm.runInContext(prismSrc, sandbox);
  vm.runInContext(mdSrc, sandbox);
  return { sandbox, document };
}

function collectNodes(node, predicate, out = []) {
  if (!node) return out;
  if (predicate(node)) out.push(node);
  for (const child of node.childNodes || []) collectNodes(child, predicate, out);
  return out;
}

test('KaTeX renders factory math equations, inline/display delimiters, calculus, and matrices safely', () => {
  const { sandbox, document } = loadMarkdownSandbox();
  const container = document.createElement('div');
  const md = [
    '**Step 1:** Production rate per machine per hour.',
    '',
    '$$\\frac{240}{6 \\times 8} = 5$$',
    '',
    '**Step 2:** Total production in \\(12\\) hours with $10$ machines:',
    '',
    '\\[10 \\times 12 \\times 5 = 600\\]',
    '',
    'Matrix $A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}$ and integral $\\int_0^1 x^2\\,dx = \\frac{1}{3}$.'
  ].join('\n');

  sandbox.renderMarkdown(container, md, () => {});
  const eqBlocks = collectNodes(container, n => String(n.className).includes('equation-block'));
  const eqInlines = collectNodes(container, n => String(n.className).includes('equation-inline'));
  assert.equal(eqBlocks.length, 2, 'expected two display equations');
  assert.ok(eqInlines.length >= 4, 'expected inline equations for \\(...\\) and $...$');

  const htmlDump = container.outerHTML;
  assert.ok(htmlDump.includes('katex'), 'expected KaTeX rendered HTML inside equations');
  assert.ok(!htmlDump.includes('equation-fallback'), 'valid equations must not fall back to raw text');
});

test('Currency values and code blocks are not misinterpreted as LaTeX math', () => {
  const { sandbox, document } = loadMarkdownSandbox();
  const container = document.createElement('div');
  const md = [
    'Laptop A costs $100 and Laptop B costs $200, or $19.99 on sale ($5-$10 discount), with tax rate $r = 8\\%$.',
    '',
    'Inline code `$x^2 + y^2$` should remain code.',
    '',
    '```bash',
    'echo "Cost is $$HOME and $PATH"',
    '```'
  ].join('\n');

  sandbox.renderMarkdown(container, md, () => {});
  const equations = collectNodes(container, n => String(n.className).includes('equation-inline'));
  assert.equal(equations.length, 1, 'only the mathematical rate r = 8% should render as math, not currency');
  const codeCards = collectNodes(container, n => String(n.className).includes('code-card'));
  assert.equal(codeCards.length, 1);
  assert.ok(container.textContent.includes('$100'));
  assert.ok(container.textContent.includes('$200'));
});

test('Incomplete and invalid LaTeX falls back cleanly and XSS payloads are neutralized', () => {
  const { sandbox, document } = loadMarkdownSandbox();
  const container = document.createElement('div');
  const md = [
    'Bad macro: $\\definitelyNotARealCommand{123}$',
    '',
    '<script>alert("xss")</script>',
    '',
    '[Bad link](javascript:alert(1))'
  ].join('\n');

  sandbox.renderMarkdown(container, md, () => {});
  const fallbacks = collectNodes(container, n => String(n.className).includes('equation-fallback'));
  assert.ok(fallbacks.length >= 1, 'invalid LaTeX should render readable fallback text');

  const scripts = collectNodes(container, n => n.tagName === 'SCRIPT');
  assert.equal(scripts.length, 0, 'raw script tags must not be executed or created');
  const links = collectNodes(container, n => n.tagName === 'A');
  for (const link of links) {
    assert.ok(!String(link.getAttribute('href') || '').startsWith('javascript:'));
  }

  // Streaming incremental test with unclosed math block
  const streamBox = document.createElement('div');
  sandbox.renderMarkdownIncremental(streamBox, 'Answer:\n\n$$\n\\frac{1}{2', () => {});
  const pending = collectNodes(streamBox, n => String(n.className).includes('streaming-math-pending'));
  assert.equal(pending.length, 1, 'unclosed streaming math block should render pending block cleanly');
});

test('KaTeX handles spaced dollar math, INR currency, list continuation math, and mid-stream LaTeX cutoffs', () => {
  const { sandbox, document } = loadMarkdownSandbox();
  const container = document.createElement('div');
  const md = [
    'Revenue is ₹420,000 ($50 discount, $100 cap).',
    '',
    '1. **Factory rate**: $ \\text{Rate} = \\frac{240}{6 \\times 8} = 5 $',
    '   Next compute: $ \\frac{240}{48} = 5 $ products',
    '2. **Quadratic**: $ ax^2 + bx + c = 0 $ yields $$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$',
    '',
    '$$\nx = \\frac{5 \\pm \\sqrt{(-5)^'
  ].join('\n');

  sandbox.renderMarkdown(container, md, () => {});
  const inlines = collectNodes(container, n => String(n.className).includes('equation-inline'));
  const blocks = collectNodes(container, n => String(n.className).includes('equation-block'));
  const ordered = collectNodes(container, n => n.tagName === 'OL');
  const items = collectNodes(container, n => n.tagName === 'LI');
  assert.ok(inlines.length >= 3, `expected spaced inline LaTeX to render as KaTeX (got ${inlines.length})`);
  assert.ok(blocks.length >= 1, 'expected inline-split display equation to render');
  assert.equal(ordered.length, 1);
  assert.equal(items.length, 2, 'multiline list continuation must stay inside the same ordered list');
  assert.ok(container.textContent.includes('₹420,000'));
  assert.ok(container.textContent.includes('$50'));
  assert.ok(container.textContent.includes('$100'));
  assert.ok(!container.innerHTML?.includes('equation-fallback') || collectNodes(container, n => String(n.className).includes('equation-fallback')).length === 0);
});

test('PrismJS tokenizes core programming languages with compact source-only copy controls', () => {
  const { sandbox, document } = loadMarkdownSandbox();
  const langs = ['python', 'javascript', 'typescript', 'sql', 'json', 'bash', 'powershell', 'html', 'css', 'java', 'c', 'cpp'];
  for (const lang of langs) {
    assert.ok(sandbox.ThinkFramePrism?.languages?.[lang], `missing Prism grammar for ${lang}`);
  }

  const copied = [];
  const container = document.createElement('div');
  const md = [
    '```python',
    'def solve(n: int) -> int:',
    '    # compute total',
    '    return n * 2',
    '```'
  ].join('\n');

  sandbox.renderMarkdown(container, md, txt => copied.push(txt));
  const gutters = collectNodes(container, n => String(n.className).includes('code-gutter'));
  assert.equal(gutters.length, 0, 'ordinary snippets have no number gutter');
  const kwTokens = collectNodes(container, n => String(n.className).includes('tok-keyword'));
  assert.ok(kwTokens.length >= 2, 'expected Prism keyword tokens for def/return');

  const copyBtn = collectNodes(container, n => String(n.className).includes('code-copy'))[0];
  assert.ok(copyBtn);
  copyBtn.click();
  assert.equal(copied.length, 1);
  assert.equal(copied[0],md.split('\n').slice(1,-1).join('\n'));
  assert.equal(copyBtn.textContent.trim(), '');
});

test('ThinkFrame AI branding, design tokens, accessibility controls, and dist secret safety hold', () => {
  const html = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
  const css = fs.readFileSync(path.join(root, 'web/styles.css'), 'utf8');
  const appJs = fs.readFileSync(path.join(root, 'web/app.js'), 'utf8');
  const clientJs = fs.readFileSync(path.join(root, 'cloud/client.js'), 'utf8');

  assert.ok(html.includes('ThinkFrame AI'));
  assert.ok(html.includes('What can I help with?') || html.includes('How can I help you today?') || html.includes('What can I help you with?'));
  assert.ok(html.includes('placeholder="Ask anything"') || html.includes('placeholder="Ask anything..."'));
  assert.ok(html.includes('/vendor/katex/katex.min.css'));
  assert.ok(html.includes('/vendor/katex/katex.min.js'));
  assert.ok(html.includes('/vendor/prism.min.js'));
  assert.ok(html.includes('/theme-init.js'));
  assert.ok(!html.includes('AI App'), 'legacy branding should not remain in web/index.html');
  assert.ok(!clientJs.includes('AI App'), 'legacy branding should not remain in cloud/client.js');

  for (const token of ['#212121', '#171717', '#ECECEC', '#FFFFFF', '#F9F9F9', '#202020']) {
    assert.ok(css.includes(token), `missing authoritative design token ${token}`);
  }
  assert.ok(css.includes('@media (prefers-reduced-motion: reduce)'));
  assert.ok(css.includes('44px'));

  for (const label of ['Ready', 'Initializing', 'Thinking...', 'Generating', 'Recovering', 'Unavailable', 'Authentication failed']) {
    assert.ok(appJs.includes(label), `missing unified status label ${label}`);
  }
  for (const artifactState of ['Preparing content', 'Generating file', 'Saving file', 'File ready', 'Generation failed']) {
    assert.ok(appJs.includes(artifactState), `missing artifact status label ${artifactState}`);
  }
  assert.ok(html.includes('id="artifact-preview"'));
  assert.ok(css.includes('.artifact-card'));
  assert.ok(!appJs.includes('TFM-8B'));
  for (const label of ['TFA 1.1 Instant','TFA 1.1 Thinking']) assert.ok(appJs.includes(label));

  const webText = ['index.html', 'app.js', 'markdown.js', 'theme-init.js', 'widgets.js']
    .filter(f => fs.existsSync(path.join(root, 'web', f)))
    .map(f => fs.readFileSync(path.join(root, 'web', f), 'utf8'))
    .join('\n');
  for (const forbidden of [/sb_secret_[A-Za-z0-9_-]{6,}/, /SUPABASE_SERVICE_ROLE_KEY/, /OLLAMA_BASIC_AUTH_PASSWORD/, /NGROK_AUTHTOKEN/]) {
    assert.ok(!forbidden.test(webText), `secret marker leaked in web bundle: ${forbidden}`);
  }

  // Optional legacy Supabase cloud bundle check (only when dist/ has been built)
  const distDir = path.join(root, 'dist');
  if (fs.existsSync(path.join(distDir, 'index.html'))) {
    assert.ok(fs.existsSync(path.join(distDir, 'vendor/katex/katex.min.js')), 'dist KaTeX bundle missing');
    assert.ok(fs.existsSync(path.join(distDir, 'vendor/prism.min.js')), 'dist Prism bundle missing');
    const distText = ['index.html', 'app.js', 'cloud.js', 'markdown.js', 'theme-init.js']
      .filter(f => fs.existsSync(path.join(distDir, f)))
      .map(f => fs.readFileSync(path.join(distDir, f), 'utf8'))
      .join('\n');
    for (const forbidden of [/sb_secret_[A-Za-z0-9_-]{6,}/, /SUPABASE_SERVICE_ROLE_KEY/, /OLLAMA_BASIC_AUTH_PASSWORD/, /NGROK_AUTHTOKEN/]) {
      assert.ok(!forbidden.test(distText), `secret marker leaked in dist bundle: ${forbidden}`);
    }
  }
});

test("a conversation URL gates the welcome view before the application loads",()=>{
  const theme=fs.readFileSync(path.join(root,"web/theme-init.js"),"utf8");
  const html=fs.readFileSync(path.join(root,"web/index.html"),"utf8");
  assert.ok(html.indexOf("theme-init.js")<html.indexOf('id="welcome"'));
  for(const pathname of ["/","/c/chat-17","/c/chat-17/"]){
    const document={documentElement:{dataset:{}}};
    vm.runInNewContext(theme,{document,location:{pathname},history:{},localStorage:{getItem:()=>"dark"}});
    assert.equal(document.documentElement.dataset.chatBoot,pathname==="/"?undefined:"loading");
  }
});

test("rendering source does not invoke the preview",()=>{
  const {sandbox,document}=loadMarkdownSandbox();
  let opened=0;
  sandbox.openSnippet=()=>{opened++;};
  const box=document.createElement("div");
  sandbox.renderMarkdown(box,"~~~html\n<script>throw Error()</script>\n~~~");
  assert.equal(opened,0);
  assert.equal(collectNodes(box,n=>n.tagName==="SCRIPT").length,0);
  const button=collectNodes(box,n=>String(n.className).includes("snippet-run"))[0];
  button.click();
  assert.equal(opened,1);
});
