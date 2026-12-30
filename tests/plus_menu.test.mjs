import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const indexHtml = fs.readFileSync(path.join(process.cwd(), "web", "index.html"), "utf8");
const appJs = fs.readFileSync(path.join(process.cwd(), "web", "app.js"), "utf8");

test("plus-menu has ChatGPT-style native tools, dynamic container, and no hardcoded providers", () => {
  for (const id of [
    "plus-upload-files",
    "plus-project-files",
    "plus-generate-image",
    "plus-web-search",
    "plus-deep-research",
    "plus-sketch",
    "plus-dynamic-tools",
    "plus-open-integrations",
    "sketch-dialog"
  ]) {
    assert.ok(indexHtml.includes(`id="${id}"`), `Missing #${id}`);
  }
  assert.doesNotMatch(indexHtml, /class="plus-connector-btn"/);
});

test("plus-menu uses fixed viewport positioning, dynamic plugin rendering, and Sketch canvas", () => {
  assert.match(appJs, /function positionPlusMenu\(\)/);
  assert.match(appJs, /async function renderPlusDynamicTools\(\)/);
  assert.match(appJs, /sketch-attach/);
});
