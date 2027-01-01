import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const appJs = fs.readFileSync(path.join(process.cwd(), "web", "app.js"), "utf8");
const stylesCss = fs.readFileSync(path.join(process.cwd(), "web", "styles.css"), "utf8");

test("scroll controller computes scrollHeight - clientHeight and does not self-cancel on scroll", () => {
  assert.match(appJs, /function getMaxScrollTop\(\)/);
  assert.match(appJs, /transcript\.scrollHeight - transcript\.clientHeight/);
  assert.match(appJs, /function scrollToBottom\(\)/);
  assert.match(appJs, /lastTranscriptTop\s*=\s*transcript\.scrollTop/);
  assert.match(appJs, /new ResizeObserver\(/);
  assert.doesNotMatch(appJs, /pendingScrollToBottom/);
});

test("scroll-to-bottom button has neutral hover border without green accent", () => {
  const hoverMatch = stylesCss.match(/\.tf-scroll-to-bottom:hover\s*\{[^}]*\}/);
  assert.ok(hoverMatch, "Missing .tf-scroll-to-bottom:hover rule");
  assert.doesNotMatch(hoverMatch[0], /var\(--accent\)/);
});
