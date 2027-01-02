import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const appJs = fs.readFileSync(path.join(process.cwd(), "web", "app.js"), "utf8");

test("composer state is conversation-scoped and New Chat never shows Stop for another chat", () => {
  assert.match(appJs, /chatGenerations:\s*new Map\(\)/);
  assert.match(appJs, /function getSelectedGenState\(\)/);
  assert.match(appJs, /function isCurrentChatGenerating\(\)/);
  assert.match(appJs, /function clearChatGenState\(chatId,\s*expectedRequestId\s*=\s*null\)/);
  assert.match(appJs, /function getChatGenState\(chatId\)/);
  assert.match(appJs, /return state\.pendingNewChatGen;/);
  assert.match(appJs, /function isCurrentChatGenerating\(\)/);
});

test("stop button prevents duplicate cancellation and newChat is never blocked by background chat", () => {
  assert.match(appJs, /if\s*\(activeGen\?\.state === "cancelling"\)\s*return;/);
  assert.match(appJs, /\$\("stop"\)\.disabled = isCancelling;/);
  assert.match(appJs, /\$\("new-chat"\)\.disabled = false;/);
});


test("saved continuation eligibility overrides stale local stats after reconnect", () => {
  const start = appJs.indexOf("function describeIncompleteStats(");
  const end = appJs.indexOf("function announceSr(", start);
  const describe = new Function(appJs.slice(start, end) + "\nreturn describeIncompleteStats;")();
  assert.equal(describe({truncated: true, done_reason: "length"}, false), null);
  assert.equal(describe({interrupted: true}, false), null);
  assert.equal(describe({truncated: true}, true).canContinue, true);
  assert.equal(describe({interrupted: true}, true).canContinue, true);
  assert.equal(describe({cancelled: true}, true).isIncomplete, false);
  assert.equal(describe({done_reason: "length"}).canContinue, true);
});
