"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
class Node {
  constructor(tag, value = "") { this.tag = tag; this.value = value; this.children = []; this.classList = {add: () => {}}; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; this.value = ""; }
  set textContent(value) { this.value = String(value); this.children = []; }
  get textContent() { return this.value + this.children.map(c => c.textContent).join(""); }
  setAttribute(name, value) { this[name] = value; }
  addEventListener(name, fn) { this[name] = fn; }
}
global.document = {createElement: tag => new Node(tag), createTextNode: text => new Node("#text", text)};
require("../web/markdown.js");
function find(node, tag) {
  return (node.tag === tag ? [node] : []).concat(node.children.flatMap(c => find(c, tag)));
}
test("formats emphasis and headings without interpreting raw HTML", () => {
  const node = new Node("div");
  renderMarkdown(node, "# Heading\n\n**Bold** <script>alert(1)</script>");
  assert.equal(find(node, "h1")[0].textContent, "Heading");
  assert.equal(find(node, "strong")[0].textContent, "Bold");
  assert.equal(find(node, "script").length, 0);
  assert.ok(node.textContent.includes("<script>alert(1)</script>"));
});
test("renders highlighted code and copies original source", () => {
  const node = new Node("div");
  let copied = "";
  renderMarkdown(node, "\x60\x60\x60python\ndef f():\n    return 42\n\x60\x60\x60", value => {copied = value;});
  assert.equal(find(node, "code")[0].textContent, "def f():\n    return 42");
  assert.ok(find(node, "span").some(s => s.className === "tok-keyword"));
  find(node, "button")[0].click();
  assert.equal(copied, "def f():\n    return 42");
});
test("renders tables and lists", () => {
  const node = new Node("div");
  renderMarkdown(node, "| A | B |\n| --- | --- |\n| 1 | 2 |\n\n- First\n- Second");
  assert.equal(find(node, "th").length, 2);
  assert.equal(find(node, "td").length, 2);
  assert.equal(find(node, "li").length, 2);
});
test("keeps Tamil, links and escaped emphasis outside code", () => {
  const root = new Node("div");
  renderMarkdown(root, "தமிழ் \\*\\*bold\\*\\* [Docs](https://example.com)\n---\n`**literal**`");
  assert.equal(find(root, "strong")[0].textContent, "bold");
  assert.equal(find(root, "a")[0].href, "https://example.com");
  assert.equal(find(root, "hr").length, 1);
  assert.equal(find(root, "code")[0].textContent, "**literal**");
});
test("renders nested lists, blockquotes, strikethrough, and strips think tags", () => {
  const root = new Node("div");
  renderMarkdown(
    root,
    "<think>hidden</think>1. Phase 1\n   - Security\n   - Performance\n2. Phase 2\n\n> Quoted ~~old~~ **new**\n\n| Col | Expr |\n| --- | --- |\n| A | `x | y` |"
  );
  assert.equal(find(root, "ol").length, 1);
  assert.equal(find(root, "ul").length, 1);
  assert.equal(find(root, "del")[0].textContent, "old");
  assert.equal(find(root, "blockquote").length, 1);
  assert.ok(!root.textContent.includes("hidden"));
  assert.equal(find(root, "td")[1].textContent, "x | y");
});
test("incremental streaming handles inline triple backticks and unclosed fences", () => {
  const root = new Node("div");
  renderMarkdownIncremental(root, "Use ```inline``` here.\n\n```python\ndef hi():\n    return 1");
  assert.equal(find(root, "code").length, 2);
  assert.ok(root.textContent.includes("def hi():"));
});
