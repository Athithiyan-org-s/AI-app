import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const indexHtml = fs.readFileSync(path.join(process.cwd(), "web", "index.html"), "utf8");
const stylesCss = fs.readFileSync(path.join(process.cwd(), "web", "styles.css"), "utf8");
const appJs = fs.readFileSync(path.join(process.cwd(), "web", "app.js"), "utf8");

test("composer uses compact single-row layout by default and expands via .is-multiline", () => {
  assert.match(stylesCss, /min-height:\s*56px;/);
  assert.match(stylesCss, /border-radius:\s*999px;/);
  assert.match(stylesCss, /\.composer\.is-multiline\s*\{[\s\S]*border-radius:\s*26px;/);
  assert.match(stylesCss, /\.composer-bottom-row\s*\{\s*display:\s*contents;/);
  assert.match(appJs, /classList\.toggle\("is-multiline"/);
});

test("composer Auto pill has no lightning icon and Send/Stop use monochrome ChatGPT colors", () => {
  assert.doesNotMatch(indexHtml, /class="model-pill-icon"/);
  assert.match(stylesCss, /\[data-theme="light"\]\s*\.composer\s*\{[\s\S]*background:\s*#FFFFFF;/);
  assert.match(stylesCss, /\[data-theme="light"\]\s*\.send,[\s\S]*background:\s*#0D0D0D;/);
});
