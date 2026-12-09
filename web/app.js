"use strict";
const $ = id => document.getElementById(id);
const state = { chats: [], selected: null, busy: false, controller: null, loadId: 0 };
const history = $("history");
const messages = $("messages");
const input = $("message");

function status(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}
function json(method, value, signal) {
  return { method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(value), signal };
}
function button(text, label, action, className) {
  const el = document.createElement("button");
  el.type = "button";
  el.textContent = text;
  el.setAttribute("aria-label", label);
  if (className) el.className = className;
  el.addEventListener("click", action);
  return el;
}
function renderHistory() {
  history.replaceChildren();
  const query = $("search").value.trim().toLowerCase();
  for (const chat of state.chats.filter(c => c.title.toLowerCase().includes(query))) {
    const row = document.createElement("div");
    row.className = "chat-item" + (state.selected === chat.id ? " active" : "");
    const name = button(chat.title, chat.title, () => selectChat(chat.id), "chat-name");
    if (state.selected === chat.id) name.setAttribute("aria-current", "true");
    const rename = button("✎", "Rename " + chat.title, () => renameChat(chat), "chat-action");
    const remove = button("×", "Delete " + chat.title, () => deleteChat(chat), "chat-action");
    for (const el of [name, rename, remove]) el.disabled = state.busy;
    row.append(name, rename, remove);
    history.append(row);
  }
  if (!history.children.length) {
    const empty = document.createElement("p");
    empty.className = "empty-history";
    empty.textContent = query ? "No matching chats." : "Your conversations appear here.";
    history.append(empty);
  }
}
async function refresh() {
  state.chats = (await api("/api/chats")).chats;
  renderHistory();
}
function scrollEnd() { $("transcript").scrollTop = $("transcript").scrollHeight; }
function addMessage(role, content, copy = true) {
  $("welcome").hidden = true;
  const article = document.createElement("article");
  article.className = "message " + role;
  article.setAttribute("aria-label", role === "user" ? "Your message" : "AI response");
  if (role === "assistant") {
    const label = document.createElement("div");
    label.className = "assistant-label";
    const icon = document.createElement("span");
    icon.className = "mark";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = "✦";
    label.append(icon, document.createTextNode("AI App"));
    article.append(label);
  }
  const text = document.createElement("div");
  text.className = "message-text";
  // Treat all user and model output as text, never as HTML.
  text.textContent = content;
  article.append(text);
  if (role === "assistant" && copy) {
    article.append(button("Copy", "Copy AI response", async () => {
      try {
        await navigator.clipboard.writeText(text.textContent);
        status("Response copied.");
      } catch { status("Clipboard unavailable. Select the text to copy.", true); }
    }, "copy"));
  }
  messages.append(article);
  scrollEnd();
  return {article, text};
}
function showChat(chat) {
  messages.replaceChildren();
  $("welcome").hidden = Boolean(chat.messages.length);
  for (const message of chat.messages) addMessage(message.role, message.content);
  scrollEnd();
}
async function selectChat(id) {
  if (state.busy) return;
  const seq = ++state.loadId;
  try {
    const chat = await api("/api/chats/" + id);
    if (seq !== state.loadId || state.busy) return;
    state.selected = id;
    showChat(chat);
    renderHistory();
    status("");
    setSidebar(false);
  } catch (error) { status(error.message, true); }
}
function newChat() {
  if (state.busy) return;
  state.loadId++;
  state.selected = null;
  messages.replaceChildren();
  $("welcome").hidden = false;
  input.value = "";
  status("");
  renderHistory();
  setSidebar(false);
  input.focus();
}
async function renameChat(chat) {
  if (state.busy) return;
  const title = window.prompt("Rename conversation", chat.title);
  if (title === null || !title.trim()) return;
  try { await api("/api/chats/" + chat.id, json("PATCH", {title})); await refresh(); }
  catch (error) { status(error.message, true); }
}
async function deleteChat(chat) {
  if (state.busy || !window.confirm("Delete this conversation and all its messages?")) return;
  try {
    await api("/api/chats/" + chat.id, {method:"DELETE"});
    if (state.selected === chat.id) newChat();
    await refresh();
  } catch (error) { status(error.message, true); }
}
function setBusy(value) {
  state.busy = value;
  $("send").disabled = value;
  $("new-chat").disabled = value;
  $("stop").hidden = !value;
  input.disabled = value;
  document.querySelectorAll("[data-prompt]").forEach(el => el.disabled = value);
  renderHistory();
}
async function readStream(response, onDelta) {
  if (!response.ok) {
    const data = await response.json();
    throw new Error(data.error || "Request failed.");
  }
  if (!response.body) throw new Error("Streaming is unavailable.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", done = false;
  function handle(line) {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "delta") onDelta(event.text);
    else if (event.type === "done") done = true;
    else if (event.type === "error") throw new Error(event.message || "Generation failed.");
  }
  try {
    for (;;) {
      const result = await reader.read();
      if (result.done) break;
      buffer += decoder.decode(result.value, {stream: true});
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) handle(line);
    }
    buffer += decoder.decode();
    if (buffer.trim()) handle(buffer);
    if (!done) throw new Error("Response ended early.");
  } finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
}
async function submit(event) {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || state.busy) return;
  state.loadId++;
  setBusy(true);
  status("Preparing response…");
  state.controller = new AbortController();
  const signal = state.controller.signal;
  let sent = false;
  try {
    if (!state.selected) {
      state.selected = (await api("/api/chats", json("POST", {}))).id;
    }
    input.value = "";
    addMessage("user", message);
    const answer = addMessage("assistant", "", false);
    sent = true;
    const response = await fetch("/api/chat", json("POST", {chat_id:state.selected, message}, signal));
    status("Generating…");
    await readStream(response, delta => {
      answer.text.append(document.createTextNode(delta));
      scrollEnd();
    });
    status("");
  } catch (error) {
    input.value = message;
    status(signal.aborted ? "Stopped viewing the response. Completed answers may still be saved." : error.message, !signal.aborted);
  } finally {
    try {
      if (sent && state.selected) showChat(await api("/api/chats/" + state.selected));
      await refresh();
    } catch (error) { status("Could not refresh saved history: " + error.message, true); }
    state.controller = null;
    setBusy(false);
    input.focus();
  }
}
function setSidebar(open) {
  $("sidebar").classList.toggle("open", open);
  $("backdrop").hidden = !open;
  $("open-sidebar").setAttribute("aria-expanded", String(open));
}
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme").textContent = theme === "dark" ? "☀" : "☾";
  $("theme").setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
  try { localStorage.setItem("ai-app-theme", theme); } catch {}
}
$("new-chat").addEventListener("click", newChat);
$("search").addEventListener("input", renderHistory);
$("composer").addEventListener("submit", submit);
$("stop").addEventListener("click", () => state.controller?.abort());
$("open-sidebar").addEventListener("click", () => setSidebar(true));
$("close-sidebar").addEventListener("click", () => setSidebar(false));
$("backdrop").addEventListener("click", () => setSidebar(false));
document.addEventListener("keydown", event => { if (event.key === "Escape") setSidebar(false); });
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
document.querySelectorAll("[data-prompt]").forEach(el => el.addEventListener("click", () => {
  input.value = el.dataset.prompt;
  input.focus();
}));
$("theme").addEventListener("click", () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
try {
  applyTheme(localStorage.getItem("ai-app-theme") === "light" ? "light" : "dark");
} catch { applyTheme("dark"); }
(async () => {
  try {
    const cfg = await api("/api/config");
    $("model").textContent = cfg.model;
    $("provider").textContent = cfg.provider === "demo" ? "Demo · No model" : "Ollama · Local";
    await refresh();
  } catch (error) { status("Could not connect to the chat server: " + error.message, true); }
})();
