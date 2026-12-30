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
  assert.match(appJs, /if\s*\(!state\.selected\)\s*\{[\s\S]*?!state\.pendingNewChatGen/);
  assert.match(appJs, /const convParam = state\.selected \? `\?conversation_id=\$\{encodeURIComponent\(state\.selected\)\}` : ""/);
});

test("stop button prevents duplicate cancellation and newChat is never blocked by background chat", () => {
  assert.match(appJs, /if\s*\(activeGen\?\.state === "cancelling"\)\s*return;/);
  assert.match(appJs, /\$\("stop"\)\.disabled = isCancelling;/);
  assert.match(appJs, /\$\("new-chat"\)\.disabled = false;/);
});
