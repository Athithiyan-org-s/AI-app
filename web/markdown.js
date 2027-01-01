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

  function stripThinkTags(text) {
    return String(text || "")
      .replace(/<think>[\s\S]*?<\/think>/gi, "")
      .replace(/\[THINK\][\s\S]*?\[\/THINK\]/gi, "")
      .replace(/<\|thought\|>[\s\S]*?<\|end_of_thought\|>/gi, "")
      .replace(/(?:<think>|\[THINK\]|<\|thought\|>)[\s\S]*$/i, "");
  }

  function unescapeMarkdownText(text) {
    return String(text || "").replace(/\\([\\`*_{}[\]()#+\-.!|>~])/g, "$1");
  }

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
      node.textContent = source;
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
    if (matchEnd < fullText.length && /\d/.test(fullText[matchEnd])) return false;

    const hasEdgeSpace = /^\s|\s$/.test(expr);
    if (hasEdgeSpace) {
      if (/\b(?:and|or|for|to|from|costs?|price|discount|budget|worth|saved|between)\b/i.test(trimmed)) return false;
      if (/^\d+(?:\.\d+)?(?:\s|$)/.test(trimmed) && !/[\\^_{}=<>±×÷]|\\frac|\\sqrt/.test(trimmed)) return false;
      if (!/(?:\\[a-zA-Z]+|[=^_{}<>±×÷]|\\[a-z]+|[a-zA-Z0-9]\s*[+\-*/^=]\s*[a-zA-Z0-9])/.test(trimmed)) return false;
      return true;
    }

    if (/^\d/.test(trimmed)) {
      if (/[-–—,\s]\s*$/.test(trimmed)) return false;
      const pureNumber = /^\d+(?:\.\d+)?$/.test(trimmed);
      if (!pureNumber && !/[\\^_{}=<>±×÷*/+\-]|\\frac|\\sqrt/.test(trimmed)) return false;
    }
    return true;
  }

  function isSafeHref(url) {
    const u = String(url || "").trim();
    return /^https?:\/\/[^\s]+$/i.test(u) || /^\/api\/[^\s]+$/.test(u) || /^mailto:[^\s@]+@[^\s@]+$/i.test(u);
  }

  function inline(node, value) {
    const pattern = /(`[^`\n]+`|\\\*\\\*[^*\n]+?\\\*\\\*|\*\*[^*\n]+\*\*|__[^_\n]+__|~~[^~\n]+~~|\*[^*\n]+\*|(?<![A-Za-z0-9_])_[^_\n]+_(?![A-Za-z0-9_])|\[[^\]\n]+\]\((?:https?:\/\/|\/api\/|mailto:)[^\s)]+\)|\$\$[^\n]+?\$\$|\\\[[^\n]+?\\\]|\\\([^\n]+?\\\)|\$[^\n$]+?\$)/g;
    let offset = 0;
    let match;
    while ((match = pattern.exec(value)) !== null) {
      const idx = match.index;
      const token = match[0];
      if (token.startsWith("$") && !token.startsWith("$$") && !isLikelyInlineDollarMath(token.slice(1, -1), value, idx, idx + token.length)) {
        pattern.lastIndex = idx + 1;
        continue;
      }
      if (idx > offset) {
        node.append(document.createTextNode(unescapeMarkdownText(value.slice(offset, idx))));
      }
      if (token.startsWith("`")) {
        node.append(el("code", token.slice(1, -1)));
      } else if (token.startsWith("[")) {
        const split = token.indexOf("](");
        const label = token.slice(1, split);
        const href = token.slice(split + 2, -1);
        if (isSafeHref(href)) {
          const link = el("a");
          inline(link, label);
          link.href = href;
          link.rel = "noreferrer noopener";
          link.target = "_blank";
          node.append(link);
        } else {
          node.append(document.createTextNode(unescapeMarkdownText(token)));
        }
      } else if (token.startsWith("$$") || token.startsWith("\\[")) {
        equation(node, token.slice(2, -2), true);
      } else if (token.startsWith("\\(")) {
        equation(node, token.slice(2, -2), false);
      } else if (token.startsWith("$")) {
        equation(node, token.slice(1, -1), false);
      } else if (token.startsWith("\\*\\*")) {
        const strong = el("strong");
        inline(strong, token.slice(4, -4));
        node.append(strong);
      } else if (token.startsWith("**") || token.startsWith("__")) {
        const strong = el("strong");
        inline(strong, token.slice(2, -2));
        node.append(strong);
      } else if (token.startsWith("~~")) {
        const del = el("del");
        inline(del, token.slice(2, -2));
        node.append(del);
      } else {
        const em = el("em");
        inline(em, token.slice(1, -1));
        node.append(em);
      }
      offset = idx + token.length;
    }
    if (offset < value.length) {
      node.append(document.createTextNode(unescapeMarkdownText(value.slice(offset))));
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
      try {
        appendPrismTokens(node,prism.tokenize(code,prism.languages[normalized]));
        if (node.textContent!==code) node.textContent=code;
      } catch {node.textContent=code;}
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

  const icons = {
    copy:"M8 8h12v12H8z M15 5V3H3v12h2",
    check:"M4 12l5 5L20 6", expand:"M14 4h6v6m0-6-7 7M10 20H4v-6m0 6 7-7",
    run:"M7 4l13 8-13 8z", more:"M4 12h.1m7.8 0h.1m7.8 0h.1"
  };
  function symbol(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
    const path = document.createElementNS(svg.namespaceURI,"path");
    for (const [k,v] of Object.entries({viewBox:"0 0 24 24",width:17,height:17,fill:"none",stroke:"currentColor","stroke-width":name==="more"?3:1.75,"stroke-linecap":"round","stroke-linejoin":"round","aria-hidden":"true"})) svg.setAttribute(k,v);
    path.setAttribute("d",icons[name]);
    svg.append(path);
    return svg;
  }
  function action(name,label,handler) {
    const b=el("button");
    b.type="button";
    b.className="snippet-action";
    b.title=label;
    b.setAttribute("aria-label",label);
    b.append(symbol(name));
    b.addEventListener("click",handler);
    return b;
  }
  function copyAction(label,read,copy) {
    let timer;
    const b=action("copy",label,async ()=>{
      let ok=false;
      try { ok=await copy(read()); } catch {}
      clearTimeout(timer);
      b.replaceChildren(symbol(ok?"check":"copy"));
      b.title=ok?"Copied":"Clipboard unavailable. Select the text to copy.";
      b.setAttribute("aria-label",b.title);
      timer=setTimeout(()=>{b.replaceChildren(symbol("copy"));b.title=label;b.setAttribute("aria-label",label);},1800);
    });
    b.classList.add("code-copy");
    return b;
  }

  function exportControl(parent, formats, getContent, getTitle, compact=false) {
    if (!root.ThinkFrameExport || !formats.length) return;
    const options = root.ThinkFrameExportOptions();
    const select = el("select");
    select.className = "action-btn artifact-export";
    select.setAttribute("aria-label", "Download or save file");
    select.append(new Option("Export", ""));
    for (const save of options.library ? [false, true] : [false]) {
      const group = el("optgroup");
      group.label = save ? "Save to Library" : "Download";
      for (const format of formats) group.append(new Option("." + format, (save ? "save:" : "get:") + format));
      select.append(group);
    }
    select.onchange = async () => {
      if (!select.value) return;
      const [mode, format] = select.value.split(":");
      select.disabled = true;
      try {
        await root.ThinkFrameExport({content:getContent(), title:getTitle(), format, save:mode === "save"});
      } catch (error) {
        const note = el("span", String(error.message || "Export failed"));
        note.setAttribute("role", "alert");
        parent.append(note);
        setTimeout(() => note.remove(), 5000);
      } finally {
        select.selectedIndex = 0;
        select.disabled = false;
      }
    };
    if (!compact) {parent.append(select);return;}
    const menu=el("label");
    menu.className="snippet-options";
    menu.title="Download or save";
    menu.append(symbol("more"),select);
    parent.append(menu);
  }

  function codeBlock(container, lines, language, copy) {
    const box = el("div"), header = el("div"), body = el("div"), pre = el("pre"), code = el("code");
    box.className = "code-card";
    header.className = "code-head";
    body.className = "code-body";
    body.tabIndex = 0;
    body.setAttribute("role", "region");
    body.setAttribute("aria-label", (language || "Plain text") + " code");
    let source = lines.join("\n");
    const lang = String(language || "txt").toLowerCase();
    const names={py:"Python",python:"Python",js:"JavaScript",javascript:"JavaScript",ts:"TypeScript",typescript:"TypeScript",sql:"SQL",css:"CSS",html:"HTML",json:"JSON",txt:"Text",bash:"Bash"};
    const langLabel=el("span",Object.hasOwn(names,lang)?names[lang]:language);
    langLabel.className="code-lang";
    header.append(langLabel);
    if (root.openSnippet) header.append(action("expand","Expand code",()=>root.openSnippet(source,lang,false)));
    header.append(copyAction("Copy code",()=>source,copy));
    if (root.openSnippet && ["html","css","js","javascript"].includes(lang)) {
      const preview=action("run",["html","css"].includes(lang)?"Preview":"Run JavaScript with console and basic body output",()=>root.openSnippet(source,lang,true));
      preview.classList.add("snippet-run");
      preview.append(el("span",["html","css"].includes(lang)?"Preview":"Run"));
      header.append(preview);
    }
    const extension = new Map([["python","py"], ["javascript","js"], ["typescript","ts"], ["c++","cpp"],
      ["rust","rs"], ["bash","sh"], ["powershell","ps1"], ["markdown","md"]]).get(lang) || lang;
    const supported = ["py","js","ts","jsx","tsx","html","css","sql","java","c","cpp","rs","go","sh","ps1","yaml","xml","json","md","txt"];
    const formats = ["csv","tsv"].includes(lang) ? ["csv","xlsx"] : [supported.includes(extension) ? extension : "txt"];
    exportControl(header, formats, () => source, () => "snippet", true);
    highlight(code, source, language);
    if (["thinkframe-widget","thinkframe-chart","thinkframe-checklist"].includes(lang)) {
      code.classList.add("language-" + lang);
    }
    pre.append(code);
    body.append(pre);
    // Keep the toolbar, selection and horizontal viewport alive as a fence grows.
    box.appendSource = next => {
      if (next + "\n" === source && code.lastChild?.nodeType===Node.TEXT_NODE && code.lastChild.data.endsWith("\n")) {
        code.lastChild.deleteData(code.lastChild.length-1,1);
        source=next;
        return true;
      }
      if (!next.startsWith(source)) return false;
      const tail = next.slice(source.length);
      if (!tail) return true;
      source = next;
      // A delta can split a keyword or string. Keep its characters intact until final highlighting.
      if (code.lastChild?.nodeType === Node.TEXT_NODE) code.lastChild.appendData(tail);
      else code.append(document.createTextNode(tail));
      box.finishHighlight = () => {
        const left = body.scrollLeft;
        code.replaceChildren();
        highlight(code, source, language);
        body.scrollLeft = left;
        delete box.finishHighlight;
      };
      return true;
    };
    box.append(header, body);
    container.append(box);
  }

  function cells(line) {
    let trimmed = String(line || "").trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|") && !trimmed.endsWith("\\|")) trimmed = trimmed.slice(0, -1);
    const out = [];
    let cur = "";
    let inCode = false;
    for (let i = 0; i < trimmed.length; i++) {
      const ch = trimmed[i];
      if (ch === "\\" && i + 1 < trimmed.length && trimmed[i + 1] === "|") {
        cur += "|";
        i++;
        continue;
      }
      if (ch === "`") {
        inCode = !inCode;
        cur += ch;
        continue;
      }
      if (ch === "|" && !inCode) {
        out.push(cur.trim());
        cur = "";
        continue;
      }
      cur += ch;
    }
    out.push(cur.trim());
    return out;
  }

  function divider(line) {
    return /\|/.test(line || "") && cells(line).every(s => /^:?-{3,}:?$/.test(s));
  }

  function table(container, headers, rows, copy) {
    const wrapper = el("div"), t = el("table"), head = el("thead"), row = el("tr"), body = el("tbody");
    wrapper.className = "table-scroll";
    wrapper.tabIndex = 0;
    wrapper.setAttribute("role","region");
    wrapper.setAttribute("aria-label","Scrollable table");
    for (const header of headers) { const c = el("th"); c.scope = "col"; inline(c, header); row.append(c); }
    head.append(row);
    for (const values of rows) {
      const r = el("tr");
      for (let j = 0; j < headers.length; j++) { const c = el("td"); inline(c, values[j] || ""); r.append(c); }
      body.append(r);
    }
    t.append(head, body);
    wrapper.append(t);
    for (let i=0;i<headers.length;i++) {
      if (rows.length && rows.every(r=>/^[$€£₹]?[+-]?\d[\d,.]*(?:%| ?[a-zA-Z]{1,4})?$/.test(r[i]||""))) {
        for (const tr of t.rows || []) tr.cells[i].classList.add("numeric");
      }
    }
    const group=el("div"), actions=el("div");
    group.className="table-group";
    actions.className="table-actions";
    const values=()=>Array.from(t.rows,r=>Array.from(r.cells,c=>c.textContent));
    actions.append(copyAction("Copy table",()=>values().map(row=>row.join("\t")).join("\n"),copy));
    exportControl(actions, ["csv","xlsx"],()=>values().map(row=>row.map(v=>{
      const safe=/^\s*[=+@-]/.test(v) && !/^[+-]?\d+(\.\d+)?$/.test(v) ? "'"+v : v;
      return '"'+safe.replaceAll('"','""')+'"';
    }).join(",")).join("\r\n"),()=>"table",true);
    group.append(actions,wrapper);
    container.append(group);
  }

  function matchListLine(line) {
    const m = String(line || "").match(/^([ \t]*)(?:([-+*])|(\d+)\.)\s+(.*)$/);
    if (!m) return null;
    const indent = m[1].replace(/\t/g, "  ").length;
    const ordered = Boolean(m[3]);
    const start = ordered ? Math.min(Number(m[3]), 1000000) : 1;
    return { indent, ordered, start, text: m[4] };
  }

  function parseListBlock(lines, startIdx, baseIndent, copy) {
    let i = startIdx;
    const first = matchListLine(lines[i]);
    if (!first) return { element: null, nextIndex: startIdx };

    const listEl = el(first.ordered ? "ol" : "ul");
    if (first.ordered && first.start !== 1) listEl.start = first.start;
    else if (first.ordered) listEl.start = 1;

    while (i < lines.length) {
      if (!lines[i].trim()) {
        // Peek ahead: if next non-empty line is a list item at >= baseIndent, keep going
        let k = i + 1;
        while (k < lines.length && !lines[k].trim()) k++;
        if (k < lines.length) {
          const peek = matchListLine(lines[k]);
          if (peek && peek.indent >= baseIndent && (peek.indent > baseIndent || peek.ordered === first.ordered)) {
            i = k;
            continue;
          }
        }
        break;
      }

      const item = matchListLine(lines[i]);
      if (!item || item.indent < baseIndent) break;
      if (item.indent === baseIndent && item.ordered !== first.ordered) break;
      if (item.indent > baseIndent) {
        // Nested list directly without parent item
        const sub = parseListBlock(lines, i, item.indent, copy);
        if (sub.element) {
          const targetLi = listEl.lastElementChild || listEl;
          targetLi.append(sub.element);
        }
        i = sub.nextIndex;
        continue;
      }

      const li = el("li");
      const lead = el("span");
      lead.className = "li-lead";
      inline(lead, item.text);
      li.append(lead);
      i++;

      while (i < lines.length) {
        const curLine = lines[i];
        if (!curLine.trim()) {
          let k = i + 1;
          while (k < lines.length && !lines[k].trim()) k++;
          if (k < lines.length) {
            const nxtItem = matchListLine(lines[k]);
            if (nxtItem && nxtItem.indent > baseIndent) {
              i = k;
              continue;
            }
          }
          break;
        }

        const subItem = matchListLine(curLine);
        if (subItem) {
          if (subItem.indent > baseIndent) {
            const sub = parseListBlock(lines, i, subItem.indent, copy);
            if (sub.element) li.append(sub.element);
            i = sub.nextIndex;
            continue;
          }
          break;
        }

        if (/^\s*(?:#{1,6}\s|>|-{3,}$|\*{3,}$|_{3,}$)/.test(curLine)) break;
        if (curLine.includes("|") && divider(lines[i + 1])) break;

        const fence = curLine.match(/^\s*(\x60{3,}|~{3,})\s*([a-zA-Z0-9_+-]{0,32})\s*$/);
        if (fence) {
          const fenceChar = fence[1][0];
          const fenceLen = fence[1].length;
          const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
          const code = [];
          i++;
          while (i < lines.length && !closeRe.test(lines[i])) code.push(lines[i++]);
          if (i < lines.length) i++;
          codeBlock(li, code, fence[2], copy);
          continue;
        }

        const subTrim = curLine.trimStart();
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

      listEl.append(li);
    }

    return { element: listEl, nextIndex: i };
  }

  function renderBlocks(container, source, copy = () => {}) {
    const cleaned = stripThinkTags(source);
    const lines = String(cleaned).replace(/\r\n?/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (/^(?:#{1,6}\s+|\*\*)?(?:solution code|example table output|here are the calculations|here is a structured comparison)[:* ]*$/i.test(line.trim()) &&
          /^\s*(?:\x60{3}|~{3}|\|)/.test(lines.slice(i+1,i+4).join("\n"))) { i++; continue; }
      // Preserve an unfenced JSON document as data, including Markdown-like strings.
      if (/^\s*[\[{]/.test(line)) {
        let end = i + 1;
        while (end < lines.length && lines[end].trim()) end++;
        const documentLines = lines.slice(i, end);
        let valid = false;
        try { JSON.parse(documentLines.join("\n")); valid = true; } catch {}
        if (valid) {
          codeBlock(container, documentLines, "json", copy);
          i = end;
          continue;
        }
      }
      if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
        container.append(el("hr")); i++; continue;
      }
      if (/^\s*(?:\$\$|\\\[)/.test(line)) {
        const trimmed = line.trimStart();
        const isDollar = trimmed.startsWith("$$");
        const end = isDollar ? "$$" : "\\]";
        let formula = trimmed.slice(2);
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
          const p = el("p", lines.slice(startIdx, i).join("\n"));
          p.className = "streaming-math-pending";
          container.append(p);
        }
        continue;
      }
      const fence = line.match(/^\s*(\x60{3,}|~{3,})\s*([a-zA-Z0-9_+-]{0,32})\s*$/);
      if (fence) {
        const fenceChar = fence[1][0];
        const fenceLen = fence[1].length;
        const lang = (fence[2] || "").toLowerCase();
        const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
        const openNestedRe = new RegExp(`^\\s*${fenceChar}{3,}\\s*[a-zA-Z0-9_+-]+\\s*$`);
        const isWriting = lang === "writing" || lang === "thinkframe-writing" || lang === "prompt";
        const code = [];
        i++;
        if (isWriting) {
          let depth = 1;
          while (i < lines.length) {
            const curLine = lines[i];
            if (openNestedRe.test(curLine)) {
              depth++;
              code.push(curLine);
              i++;
            } else if (closeRe.test(curLine)) {
              depth--;
              i++;
              if (depth === 0) break;
              code.push(curLine);
            } else {
              code.push(curLine);
              i++;
            }
          }
          const rawBody = code.join("\n").trim();
          if (!rawBody) continue;
          const firstIdx = code.findIndex(l => l.trim());
          const firstLine = firstIdx >= 0 ? code[firstIdx] : "";
          let title = lang === "prompt" ? "Prompt" : "Draft";
          let displayBody = rawBody;
          if (/^#{1,3}\s+/.test(firstLine.trim())) {
            title = firstLine.trim().replace(/^#{1,3}\s+/, "").replace(/\*\*/g, "").trim().slice(0, 80) || title;
            displayBody = code.slice(firstIdx + 1).join("\n").trim() || rawBody;
          }
          const card = el("div");
          card.className = "tf-writing-artifact";
          const header = el("div");
          header.className = "tf-writing-header";
          const titleEl = el("span", title);
          titleEl.className = "tf-writing-title";
          const actions = el("div");
          actions.className = "tf-writing-actions";
          const bodyView = el("div");
          bodyView.className = "tf-writing-body rich";
          renderBlocks(bodyView, displayBody, copy);
          const editor = el("textarea");
          editor.className = "tf-writing-editor";
          editor.value = rawBody;
          editor.hidden = true;
          editor.setAttribute("aria-label", "Edit " + title);
          const editBtn = el("button", "Edit");
          editBtn.type = "button";
          editBtn.className = "action-btn";
          let lastSavedRaw = rawBody;
          const cancelBtn = el("button", "Cancel");
          cancelBtn.type = "button";
          cancelBtn.className = "action-btn";
          cancelBtn.hidden = true;
          const closeEditor = () => {
            editor.hidden = true;
            bodyView.hidden = false;
            editBtn.textContent = "Edit";
            cancelBtn.hidden = true;
            editBtn.focus();
          };
          cancelBtn.addEventListener("click", () => {
            editor.value = lastSavedRaw;
            closeEditor();
          });
          editor.addEventListener("keydown", event => {
            if (event.key === "Escape" && !cancelBtn.disabled) cancelBtn.click();
          });
          editBtn.addEventListener("click", async () => {
            if (editor.hidden) {
              cancelBtn.hidden = false;
              editor.hidden = false;
              bodyView.hidden = true;
              editBtn.textContent = "Save";
              editor.focus();
            } else {
              const updatedRaw = editor.value.trim();
              if (!updatedRaw) { editor.focus(); return; }
              const updatedLines = updatedRaw.split(/\r?\n/);
              const uFirstIdx = updatedLines.findIndex(l => l.trim());
              const uFirst = uFirstIdx >= 0 ? updatedLines[uFirstIdx] : "";
              let nextTitle = title;
              let nextDisplay = updatedRaw;
              if (/^#{1,3}\s+/.test(uFirst.trim())) {
                nextTitle = uFirst.trim().replace(/^#{1,3}\s+/, "").replace(/\*\*/g, "").trim().slice(0, 80) || title;
                nextDisplay = updatedLines.slice(uFirstIdx + 1).join("\n").trim() || updatedRaw;
              }
              if (updatedRaw !== lastSavedRaw) {
                editBtn.disabled = cancelBtn.disabled = editor.readOnly = true;
                try {
                  const saved = await window.ThinkFrameArtifactSave?.({
                    card, content: updatedRaw, title: nextTitle, originalContent: lastSavedRaw
                  });
                  if (!saved) return;
                } finally {
                  editBtn.disabled = cancelBtn.disabled = editor.readOnly = false;
                }
              }
              editor.value = lastSavedRaw = updatedRaw;
              titleEl.textContent = title = nextTitle;
              renderBlocks(bodyView, nextDisplay, copy);
              closeEditor();
            }
          });
          const copyBtn = el("button", "Copy");
          copyBtn.type = "button";
          copyBtn.className = "action-btn";
          copyBtn.addEventListener("click", async () => {
            const copied = await copy(editor.value);
            copyBtn.textContent = copied === true ? "Copied" : "Select text to copy";
            setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
          });
          actions.append(editBtn, cancelBtn, copyBtn);
          const formats = ["md","txt","docx","pdf"];
          if (root.ThinkFrameExportOptions?.().slides) formats.push("pptx");
          if (/^\s*\|.*\|/m.test(rawBody)) formats.push("csv","xlsx");
          exportControl(actions, formats, () => editor.value, () => title);
          header.append(titleEl, actions);
          card.append(header, bodyView, editor);
          container.append(card);
          continue;
        }
        while (i < lines.length && !closeRe.test(lines[i])) code.push(lines[i++]);
        if (i < lines.length) i++;
        codeBlock(container, code, fence[2], copy);
        continue;
      }
      if (line.includes("|") && divider(lines[i + 1])) {
        const headers = cells(line), rows = []; i += 2;
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(cells(lines[i++]));
        table(container, headers, rows, copy);
        continue;
      }
      const heading = line.match(/^\s*(#{1,6})\s+(.+)$/);
      if (heading) {
        const h = el("h" + heading[1].length); inline(h, heading[2]); container.append(h); i++; continue;
      }
      const listMatch = matchListLine(line);
      if (listMatch) {
        const parsed = parseListBlock(lines, i, listMatch.indent, copy);
        if (parsed.element) container.append(parsed.element);
        i = parsed.nextIndex;
        continue;
      }
      if (/^\s*>\s?/.test(line)) {
        const quote = el("blockquote"), pieces = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) pieces.push(lines[i++].replace(/^\s*>\s?/, ""));
        renderBlocks(quote, pieces.join("\n"), copy);
        container.append(quote);
        continue;
      }
      const p = el("p"), pieces = [line]; i++;
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\s*(?:\x60{3,}|~{3,}|#{1,6}\s|[-+*]\s|\d+\.\s|>)/.test(lines[i]) &&
        !/^\s*(?:-{3,}$|\*{3,}$|_{3,}$|\$\$|\\\[)/.test(lines[i]) &&
        !(lines[i].includes("|") && divider(lines[i + 1]))
      ) {
        pieces.push(lines[i++]);
      }
      inline(p, pieces.join("\n")); container.append(p);
    }
  }

  function preserveCodeScroll(container) {
    const positions = Array.from(container.querySelectorAll?.(".code-body, .table-scroll") || [], body => body.scrollLeft);
    return () => {
      if (!positions.some(Boolean)) return;
      container.querySelectorAll(".code-body, .table-scroll").forEach((body, index) => {
        if (positions[index]) body.scrollLeft = positions[index];
      });
    };
  }

  function renderMarkdown(container, source, copy = () => {}) {
    const restore = preserveCodeScroll(container);
    container.replaceChildren();
    container.classList.add("rich");
    delete container._tfBlockCache;
    delete container._pendingMarkdown;
    renderBlocks(container, source, copy);
    restore();
  }

  function splitStableBlocks(source) {
    const cleaned = stripThinkTags(source);
    const lines = String(cleaned).replace(/\r\n?/g, "\n").split("\n");
    const blocks = [];
    let current = [];
    let fenceChar = "";
    let fenceLen = 0;
    let fenceDepth = 0;
    let fenceIsWriting = false;
    let inDisplayMath = "";

    for (const line of lines) {
      const trimmed = line.trim();
      if (!inDisplayMath) {
        if (!fenceChar) {
          const openFence = line.match(/^\s*(\x60{3,}|~{3,})\s*([a-zA-Z0-9_+-]{0,32})\s*$/);
          if (openFence) {
            const lang = (openFence[2] || "").toLowerCase();
            if (current.length && !/^\s*(?:[-*+]|\d+[.)])\s/.test(current[0])) {
              blocks.push(current.join("\n"));
              current=[];
            }
            fenceChar = openFence[1][0];
            fenceLen = openFence[1].length;
            fenceIsWriting = lang === "writing" || lang === "thinkframe-writing" || lang === "prompt";
            fenceDepth = 1;
            current.push(line);
            continue;
          }
        } else {
          const closeFence = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
          const nestedOpen = new RegExp(`^\\s*${fenceChar}{3,}\\s*[a-zA-Z0-9_+-]+\\s*$`);
          if (fenceIsWriting && nestedOpen.test(line)) {
            fenceDepth++;
          } else if (closeFence.test(line)) {
            fenceDepth--;
            if (fenceDepth <= 0) {
              fenceChar = "";
              fenceLen = 0;
              fenceDepth = 0;
              fenceIsWriting = false;
            }
          }
          current.push(line);
          if (!fenceChar) {
            blocks.push(current.join("\n"));
            current=[];
          }
          continue;
        }
      }
      if (!fenceChar) {
        if (!inDisplayMath && (/^\s*\$\$/.test(line) || /^\s*\\\[/.test(line))) {
          const delim = trimmed.startsWith("$$") ? "$$" : "\\]";
          const rest = trimmed.slice(2);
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
    if (container._pendingMarkdown) container._pendingMarkdown = {source,copy};
    const blocks = splitStableBlocks(source);
    if (!blocks.length) {
      container.replaceChildren();
      container._tfBlockCache = [];
      return;
    }
    const cache = Array.isArray(container._tfBlockCache) ? container._tfBlockCache : [];
    let prefixMatch = 0;
    const stableCount = Math.max(0, blocks.length - 1);
    // Promote unchanged trailing blocks without rebuilding their interactive children.
    while (prefixMatch < stableCount && cache[prefixMatch]?.raw === blocks[prefixMatch]) {
      cache[prefixMatch++].stable = true;
    }
    // A closing fence and the following paragraph can arrive in one packet.
    // Seal the existing card before diffing the sibling blocks.
    if (prefixMatch<stableCount && cache[prefixMatch]) {
      const next=blocks[prefixMatch], old=cache[prefixMatch].raw;
      const card=container.children[prefixMatch]?.firstChild;
      const selected=globalThis.getSelection?.();
      const fenced=next.match(/^[ \t]*(\x60{3,}|~{3,})[ \t]*[\w+-]*[ \t]*\n([\s\S]*?)\n[ \t]*\1[ \t]*$/);
      if (card?.appendSource && fenced && old.includes("\n") && next.startsWith(old)
          && (!selected || selected.isCollapsed || !selected.containsNode(card,true)) && card.appendSource(fenced[2])) {
        card.finishHighlight?.();
        cache[prefixMatch++]={raw:next,stable:true};
      }
    }
    // Append simple paragraph tails in place, preserving selection and stable siblings.
    if (prefixMatch === blocks.length - 1 && cache.length === blocks.length) {
      const old = cache[prefixMatch].raw, next = blocks[prefixMatch];
      const wrap = container.lastElementChild;
      const p = wrap?.firstChild;
      if (next === old) return;
      if (old.includes("\n") && next.startsWith(old) && p?.appendSource && wrap.childNodes.length === 1) {
        const opening = next.match(/^[ \t]*(\x60{3,}|~{3,})[ \t]*[a-zA-Z0-9_+-]{0,32}[ \t]*\n/);
        if (opening) {
          const raw = next.slice(opening[0].length);
          const marker = opening[1][0];
          const end = new RegExp("^\\s*" + marker + "{" + opening[1].length + ",}\\s*$", "m");
          const closing = end.exec(raw);
          const bodyText = closing ? raw.slice(0,closing.index).replace(/\n$/,"") : raw.replace(/(?:^|\n)[ \t]*(?:\x60{1,2}|~{1,2})$/, "");
          const selection = globalThis.getSelection?.();
          if ((!closing || !selection || selection.isCollapsed || !selection.containsNode(p,true)) && p.appendSource(bodyText)) {
            if (closing) p.finishHighlight?.();
            cache[prefixMatch].raw = next;
            return;
          }
        }
      }
      if (next.startsWith(old) && wrap?.childNodes.length === 1 && p?.tagName === "P" &&
          p.childNodes.length === 1 && p.firstChild.nodeType === Node.TEXT_NODE &&
          p.textContent === old && !/[\n\r*_`~<>#$|\[\]\\:&]/.test(next)) {
        p.firstChild.appendData(next.slice(old.length));
        cache[prefixMatch].raw = next;
        return;
      }
    }
    const selection = globalThis.getSelection?.();
    const changed = Array.from(container.children).slice(prefixMatch);
    const reading = selection && !selection.isCollapsed && changed.some(node=>selection.containsNode(node,true));
    if (reading) {
      container._pendingMarkdown = {source, copy};
      if (!container._selectionListener) {
        const resume = () => {
          if (container.isConnected && !selection.isCollapsed && selection.containsNode(container, true)) return;
          document.removeEventListener("selectionchange", resume);
          const queued = container._pendingMarkdown;
          delete container._pendingMarkdown;
          delete container._selectionListener;
          if (queued && container.isConnected) renderMarkdownIncremental(container, queued.source, queued.copy);
        };
        container._selectionListener = resume;
        document.addEventListener("selectionchange", resume);
      }
      return;
    }
    delete container._pendingMarkdown;
    const restore = preserveCodeScroll(container);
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
    restore();
  }

  root.renderMarkdown = renderMarkdown;
  root.renderMarkdownIncremental = renderMarkdownIncremental;
})(globalThis);
