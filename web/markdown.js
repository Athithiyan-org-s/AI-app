"use strict";
// Safe Markdown, KaTeX math, and PrismJS code renderer.
// Never uses innerHTML; constructs allowlisted DOM elements and text nodes only.
(function (root) {
  const el = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };

  const LANG_ALIASES = {
    py: "python",
    python: "python",
    js: "javascript",
    javascript: "javascript",
    jsx: "javascript",
    ts: "typescript",
    typescript: "typescript",
    tsx: "typescript",
    html: "markup",
    xml: "markup",
    svg: "markup",
    markup: "markup",
    css: "css",
    java: "java",
    c: "c",
    cpp: "cpp",
    "c++": "cpp",
    cc: "cpp",
    cxx: "cpp",
    sql: "sql",
    json: "json",
    bash: "bash",
    sh: "bash",
    shell: "bash",
    zsh: "bash",
    powershell: "powershell",
    ps1: "powershell",
    pwsh: "powershell",
  };

  function getKatex() {
    return root.katex && typeof root.katex.render === "function" ? root.katex : null;
  }

  function renderMathNode(node, source, display) {
    const katex = getKatex();
    if (!katex) {
      node.textContent = source;
      return;
    }
    try {
      katex.render(source, node, {
        displayMode: display,
        throwOnError: true,
        strict: false,
        trust: false,
        maxExpand: 500,
      });
    } catch {
      node.className = (node.className ? node.className + " " : "") + "equation-fallback";
      node.textContent = display ? `$$\n${source}\n$$` : `$${source}$`;
    }
  }

  function equation(container, source, display) {
    const trimmed = String(source || "").trim();
    if (!trimmed) return;
    if (display) {
      const wrap = el("div");
      wrap.className = "equation equation-block";
      const inner = el("div");
      inner.className = "equation-scroll";
      renderMathNode(inner, trimmed, true);
      wrap.append(inner);
      container.append(wrap);
      return;
    }
    const target = el("span");
    target.className = "equation equation-inline";
    renderMathNode(target, trimmed, false);
    container.append(target);
  }

  function isLikelyInlineDollarMath(expr, fullText, matchStart, matchEnd) {
    if (!expr) return false;
    const trimmed = expr.trim();
    if (!trimmed) return false;
    if (matchStart > 0 && fullText[matchStart - 1] === "\\") return false;
    // Reject if immediately followed by a digit (e.g. "$10-$20" or "$10/$20").
    if (matchEnd < fullText.length && /\d/.test(fullText[matchEnd])) return false;

    const hasEdgeSpace = /^\s|\s$/.test(expr);
    if (hasEdgeSpace) {
      // Allow spaced "$ \text{Rate} = ... $" or "$ ax^2 + bx + c = 0 $" ONLY when clearly mathematical and non-prose.
      if (/\b(?:and|or|for|to|from|costs?|price|discount|budget|worth|saved|between)\b/i.test(trimmed)) return false;
      if (/^\d+(?:\.\d+)?(?:\s|$)/.test(trimmed) && !/[\\^_{}=<>±×÷]|\\frac|\\sqrt/.test(trimmed)) return false;
      if (!/(?:\\[a-zA-Z]+|[=^_{}<>±×÷]|\\[a-z]+|[a-zA-Z0-9]\s*[+\-*/^=]\s*[a-zA-Z0-9])/.test(trimmed)) return false;
      return true;
    }

    // Do not misinterpret currency prose/ranges like "$100 and $200" or "$5-$10".
    if (/^\d/.test(trimmed)) {
      if (/[-–—,\s]\s*$/.test(trimmed)) return false;
      const pureNumber = /^\d+(?:\.\d+)?$/.test(trimmed);
      if (!pureNumber && !/[\\^_{}=<>±×÷*/+\-]|\\frac|\\sqrt/.test(trimmed)) return false;
    }
    return true;
  }

  function inline(node, value) {
    // Tokenize inline code, links, escaped asterisks, emphasis, inline display equations, and unambiguous math delimiters.
    const pattern = /(`[^`\n]+`|\\\*\\\*[^*\n]+?\\\*\\\*|\*\*[^*\n]+\*\*|\*[^*\n]+\*|__[^_\n]+__|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|\$\$[^\n]+?\$\$|\\\[[^\n]+?\\\]|\\\([^\n]+?\\\)|\$[^\n$]+?\$)/g;
    let offset = 0;
    let match;
    while ((match = pattern.exec(value)) !== null) {
      const idx = match.index;
      const token = match[0];
      if (token.startsWith("$") && !token.startsWith("$$") && !isLikelyInlineDollarMath(token.slice(1, -1), value, idx, idx + token.length)) {
        // Rewind past only the rejected '$' so subsequent inline tokens or math are not swallowed.
        pattern.lastIndex = idx + 1;
        continue;
      }
      if (idx > offset) {
        node.append(document.createTextNode(value.slice(offset, idx)));
      }
      if (token.startsWith("`")) {
        node.append(el("code", token.slice(1, -1)));
      } else if (token.startsWith("[")) {
        const split = token.indexOf("](");
        const link = el("a", token.slice(1, split));
        link.href = token.slice(split + 2, -1);
        link.rel = "noreferrer noopener";
        link.target = "_blank";
        node.append(link);
      } else if (token.startsWith("$$") || token.startsWith("\\[")) {
        equation(node, token.slice(2, -2), true);
      } else if (token.startsWith("\\(")) {
        equation(node, token.slice(2, -2), false);
      } else if (token.startsWith("$")) {
        equation(node, token.slice(1, -1), false);
      } else if (token.startsWith("\\*\\*")) {
        node.append(el("strong", token.slice(4, -4)));
      } else if (token.startsWith("**") || token.startsWith("__")) {
        node.append(el("strong", token.slice(2, -2)));
      } else {
        node.append(el("em", token.slice(1, -1)));
      }
      offset = idx + token.length;
    }
    if (offset < value.length) {
      node.append(document.createTextNode(value.slice(offset)));
    }
  }

  function appendPrismTokens(parent, tokens) {
    for (const tok of tokens) {
      if (typeof tok === "string") {
        parent.append(document.createTextNode(tok));
      } else if (tok && typeof tok === "object") {
        const span = document.createElement("span");
        const aliasList = Array.isArray(tok.alias) ? tok.alias : tok.alias ? [tok.alias] : [];
        const baseType = String(tok.type || "plain");
        const classes = ["token", baseType, "tok-" + baseType, ...aliasList.map(a => String(a))];
        span.className = classes.join(" ");
        if (Array.isArray(tok.content)) {
          appendPrismTokens(span, tok.content);
        } else if (typeof tok.content === "string") {
          span.textContent = tok.content;
        } else if (tok.content && typeof tok.content === "object") {
          appendPrismTokens(span, [tok.content]);
        }
        parent.append(span);
      }
    }
  }

  function highlight(node, code, lang) {
    const normalized = LANG_ALIASES[String(lang || "").trim().toLowerCase()] || "";
    const prism = root.ThinkFramePrism || root.Prism;
    if (prism && normalized && prism.languages && prism.languages[normalized]) {
      const tokens = prism.tokenize(code, prism.languages[normalized]);
      appendPrismTokens(node, tokens);
      return;
    }
    if (!/^(python|py|javascript|js|typescript|ts|json)$/i.test(lang || "")) {
      node.textContent = code;
      return;
    }
    const pattern = /(#[^\n]*|\/\/[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:def|class|return|import|from|if|elif|else|for|while|try|except|finally|with|as|in|is|not|and|or|True|False|None|const|let|var|function|async|await|new|throw|catch|export|default|true|false|null|undefined|break|continue|print)\b|\b\d+(?:\.\d+)?\b)/g;
    let offset = 0;
    for (const match of code.matchAll(pattern)) {
      node.append(document.createTextNode(code.slice(offset, match.index)));
      const token = match[0];
      const kind = /^(#|\/\/)/.test(token) ? "comment" : /^["']/.test(token) ? "string" : /^\d/.test(token) ? "number" : "keyword";
      const span = el("span", token);
      span.className = "tok-" + kind;
      node.append(span);
      offset = match.index + token.length;
    }
    node.append(document.createTextNode(code.slice(offset)));
  }

  function codeBlock(container, lines, language, copy) {
    const box = el("div"), header = el("div"), body = el("div"), pre = el("pre"), code = el("code");
    box.className = "code-card";
    header.className = "code-head";
    body.className = "code-body";
    const source = lines.join("\n");
    const btn = el("button", "Copy code");
    btn.type = "button";
    btn.className = "code-copy";
    btn.addEventListener("click", () => {
      copy(source);
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = "Copy code"; }, 1800);
    });
    const langLabel = el("span", language || "text");
    langLabel.className = "code-lang";
    header.append(langLabel, btn);

    if (lines.length >= 3) {
      const gutter = el("div");
      gutter.className = "code-gutter";
      gutter.setAttribute("aria-hidden", "true");
      gutter.textContent = lines.map((_, idx) => String(idx + 1)).join("\n");
      body.append(gutter);
    }
    highlight(code, source, language);
    pre.append(code);
    body.append(pre);
    box.append(header, body);
    container.append(box);
  }

  function cells(line) { return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(s => s.trim()); }
  function divider(line) { return /\|/.test(line || "") && cells(line).every(s => /^:?-{3,}:?$/.test(s)); }
  function table(container, headers, rows) {
    const wrapper = el("div"), t = el("table"), head = el("thead"), row = el("tr"), body = el("tbody");
    wrapper.className = "table-scroll";
    for (const header of headers) { const c = el("th"); c.scope = "col"; inline(c, header); row.append(c); }
    head.append(row);
    for (const values of rows) {
      const r = el("tr");
      for (let j = 0; j < headers.length; j++) { const c = el("td"); inline(c, values[j] || ""); r.append(c); }
      body.append(r);
    }
    t.append(head, body);
    wrapper.append(t);
    container.append(wrapper);
  }

  function renderBlocks(container, source, copy = () => {}) {
    const lines = String(source).replace(/\r\n?/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
        container.append(el("hr")); i++; continue;
      }
      if (/^\s*(?:\$\$|\\\[)/.test(line)) {
        const trimmed = line.trimStart();
        const isDollar = trimmed.startsWith("$$");
        const end = isDollar ? "$$" : "\\]";
        let formula = trimmed.slice(2);
        // Single-line display math: $$ ... $$ or \[ ... \]
        if (formula.trimEnd().endsWith(end) && formula.trim().length > 0) {
          equation(container, formula.trimEnd().slice(0, -2), true);
          i++;
          continue;
        }
        const startIdx = i;
        i++;
        let closed = false;
        while (i < lines.length) {
          const next = lines[i++];
          if (next.trimEnd().endsWith(end)) {
            formula += "\n" + next.trimEnd().slice(0, -2);
            closed = true;
            break;
          }
          formula += "\n" + next;
        }
        if (closed) {
          equation(container, formula, true);
        } else {
          // Incomplete streaming LaTeX block: render safely as readable text without throwing.
          const p = el("p", lines.slice(startIdx, i).join("\n"));
          p.className = "streaming-math-pending";
          container.append(p);
        }
        continue;
      }
      const fence = line.match(/^\s*\x60{3,}\s*([a-zA-Z0-9_+-]{0,32})\s*$/);
      if (fence) {
        const code = []; i++;
        while (i < lines.length && !/^\s*\x60{3,}\s*$/.test(lines[i])) code.push(lines[i++]);
        if (i < lines.length) i++;
        codeBlock(container, code, fence[1], copy);
        continue;
      }
      if (line.includes("|") && divider(lines[i + 1])) {
        const headers = cells(line), rows = []; i += 2;
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(cells(lines[i++]));
        table(container, headers, rows);
        continue;
      }
      const heading = line.match(/^(#{1,6})\s+(.+)$/);
      if (heading) {
        const h = el("h" + heading[1].length); inline(h, heading[2]); container.append(h); i++; continue;
      }
      const list = line.match(/^\s*(?:([-+*])|(\d+)\.)\s+(.+)$/);
      if (list) {
        const ordered = Boolean(list[2]), l = el(ordered ? "ol" : "ul");
        if (ordered) l.start = Math.min(Number(list[2]), 1000000);
        while (i < lines.length) {
          const item = lines[i].match(/^\s*(?:([-+*])|(\d+)\.)\s+(.+)$/);
          if (!item || Boolean(item[2]) !== ordered) break;
          const li = el("li");
          const firstPara = el("span");
          firstPara.className = "li-lead";
          inline(firstPara, item[3]);
          li.append(firstPara);
          i++;

          // Preserve indented/subsequent math or detail lines inside this list item instead of collapsing them.
          while (
            i < lines.length &&
            lines[i].trim() &&
            !/^\s*(?:([-+*])|(\d+)\.)\s+/.test(lines[i]) &&
            !/^\s*(?:\x60{3,}|#{1,6}\s|>|-{3,}$|\*{3,}$|_{3,}$)/.test(lines[i]) &&
            !(lines[i].includes("|") && divider(lines[i + 1]))
          ) {
            const subTrim = lines[i].trimStart();
            if (subTrim.startsWith("$$") || subTrim.startsWith("\\[")) {
              const end = subTrim.startsWith("$$") ? "$$" : "\\]";
              let formula = subTrim.slice(2);
              if (formula.trimEnd().endsWith(end) && formula.trim().length > 0) {
                equation(li, formula.trimEnd().slice(0, -2), true);
                i++;
                continue;
              }
              const subStart = i;
              i++;
              let subClosed = false;
              while (i < lines.length) {
                const nxt = lines[i++];
                if (nxt.trimEnd().endsWith(end)) {
                  formula += "\n" + nxt.trimEnd().slice(0, -2);
                  subClosed = true;
                  break;
                }
                formula += "\n" + nxt;
              }
              if (subClosed) {
                equation(li, formula, true);
              } else {
                const pendingEl = el("div", lines.slice(subStart, i).join("\n"));
                pendingEl.className = "streaming-math-pending";
                li.append(pendingEl);
              }
              continue;
            }
            const subLine = el("div");
            subLine.className = "li-subline";
            inline(subLine, subTrim);
            li.append(subLine);
            i++;
          }
          l.append(li);
        }
        container.append(l); continue;
      }
      if (/^>\s?/.test(line)) {
        const quote = el("blockquote"), pieces = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) pieces.push(lines[i++].replace(/^>\s?/, ""));
        inline(quote, pieces.join("\n")); container.append(quote); continue;
      }
      const p = el("p"), pieces = [line]; i++;
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\s*(?:\x60{3,}|#{1,6}\s|[-+*]\s|\d+\.\s|>)/.test(lines[i]) &&
        !/^\s*(?:-{3,}$|\*{3,}$|_{3,}$|\$\$|\\\[)/.test(lines[i]) &&
        !(lines[i].includes("|") && divider(lines[i + 1]))
      ) {
        pieces.push(lines[i++]);
      }
      inline(p, pieces.join("\n")); container.append(p);
    }
  }

  function renderMarkdown(container, source, copy = () => {}) {
    container.replaceChildren();
    container.classList.add("rich");
    delete container._tfBlockCache;
    renderBlocks(container, source, copy);
  }

  function splitStableBlocks(source) {
    const lines = String(source).replace(/\r\n?/g, "\n").split("\n");
    const blocks = [];
    let current = [];
    let inFence = false;
    let inDisplayMath = "";

    for (const line of lines) {
      const trimmed = line.trim();
      if (!inDisplayMath && /^\s*\x60{3,}/.test(line)) {
        inFence = !inFence;
        current.push(line);
        continue;
      }
      if (!inFence) {
        if (!inDisplayMath && (/^\s*\$\$/.test(line) || /^\s*\\\[/.test(line))) {
          const delim = trimmed.startsWith("$$") ? "$$" : "\\]";
          const openerLen = 2;
          const rest = trimmed.slice(openerLen);
          if (!rest.trimEnd().endsWith(delim)) {
            inDisplayMath = delim;
          }
          current.push(line);
          continue;
        }
        if (inDisplayMath && trimmed.endsWith(inDisplayMath)) {
          inDisplayMath = "";
          current.push(line);
          continue;
        }
        if (!inDisplayMath && trimmed === "") {
          if (current.length) {
            blocks.push(current.join("\n"));
            current = [];
          }
          continue;
        }
      }
      current.push(line);
    }
    if (current.length) blocks.push(current.join("\n"));
    return blocks;
  }

  function renderMarkdownIncremental(container, source, copy = () => {}) {
    container.classList.add("rich");
    const blocks = splitStableBlocks(source);
    if (!blocks.length) {
      container.replaceChildren();
      container._tfBlockCache = [];
      return;
    }
    const cache = Array.isArray(container._tfBlockCache) ? container._tfBlockCache : [];
    // Freeze every block except the last actively streaming block.
    let prefixMatch = 0;
    const stableCount = Math.max(0, blocks.length - 1);
    while (prefixMatch < stableCount && prefixMatch < cache.length && cache[prefixMatch].raw === blocks[prefixMatch] && cache[prefixMatch].stable) {
      prefixMatch++;
    }
    // Remove stale trailing DOM nodes from prefixMatch onward.
    while (container.children.length > prefixMatch) {
      container.lastElementChild.remove();
    }
    const nextCache = cache.slice(0, prefixMatch);
    for (let idx = prefixMatch; idx < blocks.length; idx++) {
      const wrap = el("div");
      wrap.className = "md-block";
      renderBlocks(wrap, blocks[idx], copy);
      container.append(wrap);
      nextCache.push({ raw: blocks[idx], stable: idx < stableCount });
    }
    container._tfBlockCache = nextCache;
  }

  root.renderMarkdown = renderMarkdown;
  root.renderMarkdownIncremental = renderMarkdownIncremental;
})(globalThis);
