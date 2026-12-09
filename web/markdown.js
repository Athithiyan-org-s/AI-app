"use strict";
// Deliberately bounded Markdown subset. Only create known DOM nodes and text.
(function (root) {
  const el = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  let mathLoader;
  function equation(node, source, display) {
    const target = el(display ? "div" : "span", source);
    target.className = "equation";
    node.append(target);
    if (!mathLoader) mathLoader = new Promise((resolve, reject) => {
      const script = el("script");
      script.src = "/temml.min.js";
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
    mathLoader.then(() => {
      root.temml.render(source, target, {displayMode:display, trust:false, maxExpand:500, throwOnError:true});
    }).catch(() => { target.textContent = source; });
  }
  function inline(node, value) {
    const pattern = /(`[^`\n]+`|\\\*\\\*[^*\n]+?\\\*\\\*|\*\*[^*\n]+\*\*|\*[^*\n]+\*|__[^_\n]+__|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|\\\([\s\S]+?\\\)|\$[^\s$][^$\n]*?\$)/g;
    let offset = 0;
    for (const match of value.matchAll(pattern)) {
      node.append(document.createTextNode(value.slice(offset, match.index)));
      const token = match[0];
      if (token.startsWith("`")) node.append(el("code", token.slice(1, -1)));
      else if (token.startsWith("[")) {
        const split = token.indexOf("](");
        const link = el("a", token.slice(1, split));
        link.href = token.slice(split + 2, -1);
        link.rel = "noreferrer noopener";
        node.append(link);
      } else if (token.startsWith("\\(")) equation(node, token.slice(2,-2), false);
      else if (token.startsWith("$")) equation(node, token.slice(1,-1), false);
      else if (token.startsWith("\\*\\*")) node.append(el("strong", token.slice(4,-4)));
      else if (token.startsWith("**") || token.startsWith("__")) node.append(el("strong", token.slice(2, -2)));
      else node.append(el("em", token.slice(1, -1)));
      offset = match.index + token.length;
    }
    node.append(document.createTextNode(value.slice(offset)));
  }
  function highlight(node, code, lang) {
    if (!/^(python|py|javascript|js|typescript|ts|json)$/i.test(lang)) {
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
    const box = el("div"), header = el("div"), pre = el("pre"), code = el("code");
    box.className = "code-card";
    header.className = "code-head";
    const btn = el("button", "Copy code");
    btn.type = "button";
    const source = lines.join("\n");
    btn.addEventListener("click", () => copy(source));
    header.append(el("span", language || "Code"), btn);
    highlight(code, source, language);
    pre.append(code);
    box.append(header, pre);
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
  function renderMarkdown(container, source, copy = () => {}) {
    container.replaceChildren();
    container.classList.add("rich");
    const lines = String(source).replace(/\r\n?/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
        container.append(el("hr")); i++; continue;
      }
      if (/^\s*(?:\$\$|\\\[)/.test(line)) {
        const end = line.trimStart().startsWith("$$") ? "$$" : "\\]";
        let formula = line.trimStart().slice(2);
        i++;
        while (!formula.trimEnd().endsWith(end) && i < lines.length) formula += "\n" + lines[i++];
        equation(container, formula.trimEnd().endsWith(end) ? formula.trimEnd().slice(0,-2) : formula, true);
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
      if (line.includes("|") && divider(lines[i+1])) {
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
          const li = el("li"); inline(li, item[3]); l.append(li); i++;
        }
        container.append(l); continue;
      }
      if (/^>\s?/.test(line)) {
        const quote = el("blockquote"), pieces = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) pieces.push(lines[i++].replace(/^>\s?/, ""));
        inline(quote, pieces.join("\n")); container.append(quote); continue;
      }
      const p = el("p"), pieces = [line]; i++;
      while (i < lines.length && lines[i].trim() && !/^\s*(?:\x60{3,}|#{1,6}\s|[-+*]\s|\d+\.\s|>)/.test(lines[i]) &&
             !/^\s*(?:-{3,}$|\*{3,}$|_{3,}$|\$\$|\\\[)/.test(lines[i]) && !(lines[i].includes("|") && divider(lines[i+1]))) pieces.push(lines[i++]);
      inline(p, pieces.join("\n")); container.append(p);
    }
  }
  root.renderMarkdown = renderMarkdown;
})(globalThis);
