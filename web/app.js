"use strict";
const $ = id => document.getElementById(id);
const state = { chats: [], selected: null, busy: false, controller: null, loadId: 0, online: false, models: [], config: null, modelLoading: false };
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
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); status("Copied."); }
  catch { status("Clipboard unavailable. Select the text to copy.", true); }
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
  if (role === "assistant" && copy) renderMarkdown(text, content, copyText);
  else text.textContent = content;
  article.append(text);
  if (role === "assistant" && copy) {
    article.append(button("Copy", "Copy AI response", () => copyText(content), "copy"));
  }
  messages.append(article);
  scrollEnd();
  return {article, text};
}
function showChat(chat) {
  messages.replaceChildren();
  $("welcome").hidden = Boolean(chat.messages.length);
  for (const message of chat.messages) addMessage(message.role, message.content);
  if (chat.messages.some(message => message.role === "user")) {
    const last = chat.messages[chat.messages.length - 1];
    messages.append(button(last.role === "assistant" ? "Regenerate" : "Retry response",
      "Regenerate the last AI response", () => runGeneration(null, true), "retry"));
  }
  updateControls();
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
function updateControls() {
  const unavailable = !state.online || !state.models.length || state.busy || state.modelLoading;
  $("send").disabled = unavailable;
  $("model").disabled = unavailable;
  $("refresh-models").disabled = state.busy || state.modelLoading || !state.online;
  $("new-chat").disabled = state.busy;
  $("stop").hidden = !state.busy;
  input.disabled = state.busy;
  document.querySelectorAll("[data-prompt], .retry").forEach(el => el.disabled = unavailable);
}
function setBusy(value) {
  state.busy = value;
  updateControls();
  renderHistory();
}
function setOnline(online) {
  state.online = online;
  const indicator = $("connection");
  indicator.textContent = online ? "Backend online" : "Backend offline";
  indicator.className = "connection " + (online ? "online" : "offline");
  updateControls();
}
async function loadModels() {
  if (state.modelLoading) return;
  state.modelLoading = true;
  updateControls();
  try {
    const previous = $("model").value;
    let saved = "";
    try { saved = localStorage.getItem("ai-app-model") || ""; } catch {}
    const data = await api("/api/models");
    state.models = data.models;
    const selector = $("model");
    selector.replaceChildren();
    if (!state.models.length) {
      const option = document.createElement("option");
      option.textContent = "No installed models";
      option.value = "";
      selector.append(option);
      $("provider").textContent = "No installed models";
      return;
    }
    for (const model of state.models) {
      const option = document.createElement("option");
      option.value = model; option.textContent = model;
      selector.append(option);
    }
    const choice = [saved, previous, state.config?.model].find(m => state.models.includes(m));
    selector.value = choice || state.models[0];
    $("provider").textContent = state.config?.provider === "demo" ? "Demo · No model" : "Ollama · Local";
  } catch (error) {
    state.models = [];
    $("model").replaceChildren();
    const option = document.createElement("option");
    option.textContent = "Models unavailable"; option.value = "";
    $("model").append(option);
    $("provider").textContent = "Model discovery failed";
    throw error;
  } finally {
    state.modelLoading = false;
    updateControls();
  }
}
let probing = false;
async function checkConnection() {
  if (probing) return;
  probing = true;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 4000);
  const wasOnline = state.online;
  try {
    state.config = await api("/api/config", {signal:controller.signal});
    setOnline(true);
    if (!wasOnline && !state.busy) {
      try { await loadModels(); } catch (error) { status(error.message, true); }
      try {
        await refresh();
        if (state.selected) showChat(await api("/api/chats/" + state.selected));
      } catch (error) { status("History unavailable: " + error.message, true); }
    }
  } catch { setOnline(false); }
  finally { clearTimeout(timer); probing = false; }
}
async function readStream(response, onDelta, onStatus, onStats) {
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
    else if (event.type === "status") onStatus(event.text);
    else if (event.type === "stats") onStats(event.stats);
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
  if (message) await runGeneration(message, false);
}
async function runGeneration(message, retry) {
  if (state.busy || !state.online || !state.models.length || state.modelLoading || (retry && !state.selected)) return;
  state.loadId++;
  setBusy(true);
  const start = performance.now();
  let phase = "Preparing response", stats = {}, failure = "", sent = false, attempted = false;
  const tick = () => status(phase + " · " + Math.floor((performance.now() - start) / 1000) + "s");
  tick();
  const timer = setInterval(tick, 1000);
  state.controller = new AbortController();
  const signal = state.controller.signal;
  try {
    if (!state.selected) {
      state.selected = (await api("/api/chats", json("POST", {}))).id;
    }
    if (signal.aborted) throw new Error("Stopped.");
    if (!retry) {
      input.value = "";
      addMessage("user", message);
    }
    const answer = addMessage("assistant", "", false);
    sent = true;
    const payload = {chat_id:state.selected, model:$("model").value};
    if (!retry) payload.message = message;
    attempted = true;
    const response = await fetch(retry ? "/api/retry" : "/api/chat", json("POST", payload, signal));
    await readStream(response, delta => {
      answer.text.append(document.createTextNode(delta));
      scrollEnd();
    }, text => { phase = text; tick(); }, value => { stats = value || {}; });
  } catch (error) {
    failure = signal.aborted ? "Stopped viewing the response. The model may still be finishing." : error.message;
    if (!attempted && !retry) input.value = message;
  } finally {
    clearInterval(timer);
    let historyWarning = "";
    try {
      if (sent && state.selected) {
        const saved = await api("/api/chats/" + state.selected);
        // If the rejected request never saved the user turn, restore the draft.
        if (failure && !retry && (!saved.messages.length || saved.messages[saved.messages.length-1].content !== message) &&
            !saved.messages.some(m => m.role === "user" && m.content === message)) input.value = message;
        showChat(saved);
      }
      await refresh();
    } catch (error) {
      historyWarning = "Saved history could not be refreshed: " + error.message;
      if (!retry && failure) input.value = message;
      checkConnection();
    }
    if (failure || historyWarning) status([failure, historyWarning].filter(Boolean).join(" · "), !signal.aborted || Boolean(historyWarning));
    else {
      const seconds = ((performance.now() - start) / 1000).toFixed(1);
      const speed = stats.eval_duration > 0 && Number.isFinite(stats.eval_count) ? " · " + (stats.eval_count * 1e9 / stats.eval_duration).toFixed(1) + " tokens/s" : "";
      status("Completed in " + seconds + "s" + (Number.isFinite(stats.eval_count) ? " · " + stats.eval_count + " tokens" : "") + speed);
    }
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
$("model").addEventListener("change", () => {
  try { localStorage.setItem("ai-app-model", $("model").value); } catch {}
});
$("refresh-models").addEventListener("click", async () => {
  try { await loadModels(); status(state.models.length + " installed model(s) available."); }
  catch (error) { status(error.message, true); }
});
try {
  applyTheme(localStorage.getItem("ai-app-theme") === "light" ? "light" : "dark");
} catch { applyTheme("dark"); }
updateControls();
checkConnection();
setInterval(checkConnection, 8000);
