"use strict";
const $ = id => document.getElementById(id);
const state = { chats: [], selected: null, busy: false, controller: null, loadId: 0, online: false, models: [], config: null, modelLoading: false };
const history = $("history");
const messages = $("messages");
const input = $("message");

function status(text, error = false, announcement = text) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
  const live = $("status-announcement");
  if (live.textContent !== announcement) live.textContent = announcement;
}

async function api(path, options = {}) {
  const response = await (window.workspaceFetch || fetch)(path, options);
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
let pinned = new Set();
try {
  const saved = JSON.parse(localStorage.getItem("ai-app-pins") || "[]");
  if (Array.isArray(saved)) pinned = new Set(saved.filter(id => typeof id === "string"));
} catch {}
async function togglePin(id) {
  if (window.workspaceFetch) {
    try { await api("/api/chats/" + id, json("PATCH",{pinned:!pinned.has(id)})); await refresh(); }
    catch(error){status(error.message,true)}
    return;
  }
  if (pinned.has(id)) pinned.delete(id);
  else pinned.add(id);
  try { localStorage.setItem("ai-app-pins", JSON.stringify([...pinned])); } catch {}
  renderHistory();
  history.querySelector('[data-pin="' + id + '"]')?.focus();
}
function renderHistory() {
  const focused = history.contains(document.activeElement) ? document.activeElement : null;
  const focusedChat = focused?.dataset.chatId;
  const focusedAction = focused?.dataset.chatAction;
  history.replaceChildren();
  const query = $("search").value.trim().toLowerCase();
  $("topic").textContent = state.chats.find(c => c.id === state.selected)?.title || "New chat";
  let previousGroup;
  const day = date => Date.UTC(date.getFullYear(), date.getMonth(), date.getDate());
  const today = day(new Date());
  const visible = state.chats.filter(c => c.title.toLowerCase().includes(query));
  visible.sort((a,b) => Number(pinned.has(b.id)) - Number(pinned.has(a.id)));
  for (const chat of visible) {
    const age = (today - day(new Date(chat.updated_at))) / 86400000;
    const group = pinned.has(chat.id) ? "Pinned" : age <= 0 ? "Today" : age === 1 ? "Yesterday" : age <= 7 ? "Previous 7 days" : "Older";
    if (group !== previousGroup) {
      const heading = document.createElement("h2");
      heading.className = "group-title";
      heading.textContent = group;
      history.append(heading);
      previousGroup = group;
    }
    const row = document.createElement("div");
    row.className = "chat-item" + (state.selected === chat.id ? " active" : "");
    const name = button(chat.title, chat.title, () => selectChat(chat.id), "chat-name");
    if (state.selected === chat.id) name.setAttribute("aria-current", "true");
    const rename = button("✎", "Rename " + chat.title, () => renameChat(chat), "chat-action");
    const remove = button("×", "Delete " + chat.title, () => deleteChat(chat), "chat-action");
    const pin = button(pinned.has(chat.id) ? "★" : "☆", (pinned.has(chat.id) ? "Unpin " : "Pin ") + chat.title, () => togglePin(chat.id), "chat-action");
    pin.dataset.pin = chat.id;
    pin.title = pin.getAttribute("aria-label");
    for (const [el, action] of [[name, "open"], [pin, "pin"], [rename, "rename"], [remove, "delete"]]) {
      el.dataset.chatId = chat.id;
      el.dataset.chatAction = action;
      el.disabled = state.busy;
    }
    row.append(name, pin, rename, remove);
    history.append(row);
  }
  if (!history.children.length) {
    const empty = document.createElement("p");
    empty.className = "empty-history";
    empty.textContent = query ? "No matching chats." : "Your conversations appear here.";
    history.append(empty);
  }
  if (focusedChat && focusedAction) {
    const replacement = Array.from(history.querySelectorAll("button")).find(el =>
      el.dataset.chatId === focusedChat && el.dataset.chatAction === focusedAction && !el.disabled);
    (replacement || $("search")).focus({preventScroll:true});
  }
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); status("Copied."); }
  catch { status("Clipboard unavailable. Select the text to copy.", true); }
}
async function refresh() {
  state.chats = (await api("/api/chats")).chats;
  if (window.workspaceFetch) pinned = new Set(state.chats.filter(c => c.pinned).map(c => c.id));
  renderHistory();
}
let follow = true;
const transcript = $("transcript");
transcript.addEventListener("scroll", () => {
  follow = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 64;
  $("jump").hidden = follow;
}, {passive:true});
$("jump").onclick = () => { follow = true; scrollEnd(); };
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
    icon.textContent = "✳︎";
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
  return {article, text};
}
function showChat(chat) {
  messages.replaceChildren();
  $("welcome").hidden = Boolean(chat.messages.length);
  for (const message of chat.messages) {
    const {article} = addMessage(message.role, message.content);
    if (message.role === "user") {
      article.append(button("Edit in new chat", "Edit message in a new conversation", () => {
        if (state.busy) return;
        newChat();
        state.fork = {chat_id:chat.id, before_id:message.id};
        input.value = message.content;
        resizeInput();
      }, "copy"));
    }
  }
  if (chat.messages.some(message => message.role === "user")) {
    const last = chat.messages[chat.messages.length - 1];
    messages.append(button(last.role === "assistant" ? "Regenerate" : "Retry response",
      "Regenerate the last AI response", () => runGeneration(null, true), "retry"));
  }
  updateControls();
  if (follow) scrollEnd();
}
async function selectChat(id) {
  if (state.busy) return;
  const seq = ++state.loadId;
  try {
    const chat = await api("/api/chats/" + id);
    if (seq !== state.loadId || state.busy) return;
    if (state.selected !== id) {
      clearAttachment();
      input.value = "";
      resizeInput();
    }
    state.selected = id;
    follow = true;
    state.fork = null;
    showChat(chat);
    renderHistory();
    status("");
    setSidebar(false);
  } catch (error) { status(error.message, true); }
}
function newChat() {
  if (state.busy) return;
  clearAttachment();
  state.loadId++;
  state.selected = null;
  state.fork = null;
  follow = true;
  $("jump").hidden = true;
  messages.replaceChildren();
  $("welcome").hidden = false;
  input.value = "";
  resizeInput();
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
  $("attach").disabled = state.busy;
  $("remove-file").disabled = state.busy;
  $("model").disabled = unavailable;
  $("refresh-models").disabled = state.busy || state.modelLoading || !state.online;
  $("new-chat").disabled = state.busy;
  $("stop").hidden = !state.busy;
  input.disabled = state.busy;
  document.querySelectorAll("[data-prompt], .user .copy").forEach(el => el.disabled = state.busy);
  document.querySelectorAll(".retry").forEach(el => el.disabled = unavailable);
}
function setBusy(value) {
  state.busy = value;
  updateControls();
  renderHistory();
}
function setOnline(online) {
  state.online = online;
  const indicator = $("connection");
  const label = online ? (window.workspaceFetch ? "Cloud connected" : "Backend online") : "Backend offline";
  if (indicator.textContent !== label) indicator.textContent = label;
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
      $("provider").textContent = window.workspaceFetch ? "Worker offline or no models" : "No installed models";
      return;
    }
    for (const model of state.models) {
      const option = document.createElement("option");
      option.value = model; option.textContent = model;
      selector.append(option);
    }
    const choice = [saved, previous, state.config?.model].find(m => state.models.includes(m));
    selector.value = choice || state.models[0];
    $("provider").textContent = state.config?.provider === "demo" ? "Demo · No model" : window.workspaceFetch ? "Worker online · Ollama" : "Ollama · Local";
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
async function readStream(response, onDelta, onStatus, onStats, onReset) {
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
    else if (event.type === "reset") onReset?.();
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
  let message = input.value.trim();
  if (attachment) {
    message = [message, "File: " + attachment.name + "\n" + attachment.text].filter(Boolean).join("\n\n");
    if (message.length > 12000) { status("The message and file exceed 12,000 characters.", true); return; }
  }
  if (message) await runGeneration(message, false);
}
async function runGeneration(message, retry) {
  if (state.busy || !state.online || !state.models.length || state.modelLoading || (retry && !state.selected)) return;
  state.loadId++;
  setBusy(true);
  const start = performance.now();
  let phase = "Preparing response", stats = {}, failure = "", sent = false, attempted = false;
  const tick = () => status(phase + " · " + Math.floor((performance.now() - start) / 1000) + "s", false, phase);
  tick();
  const timer = setInterval(tick, 1000);
  state.controller = new AbortController();
  const signal = state.controller.signal;
  try {
    if (!state.selected) {
      state.selected = (await api("/api/chats", json("POST", state.fork ? {fork:state.fork} : {}))).id;
      state.fork = null;
    }
    if (signal.aborted) throw new Error("Stopped.");
    if (!retry) {
      input.value = "";
      clearAttachment();
      resizeInput();
      addMessage("user", message);
    }
    const answer = addMessage("assistant", "", false);
    sent = true;
    const payload = {chat_id:state.selected, model:$("model").value};
    if (!retry) payload.message = message;
    attempted = true;
    const response = await (window.workspaceFetch || fetch)(retry ? "/api/retry" : "/api/chat", json("POST", payload, signal));
    let pending = "", frame = 0;
    const flush = () => {
      frame = 0;
      if (!answer.text.isConnected) return;
      answer.text.append(document.createTextNode(pending));
      pending = "";
      if (follow) scrollEnd();
    };
    await readStream(response, delta => {
      pending += delta;
      if (!frame) frame = requestAnimationFrame(flush);
    }, text => { phase = text; tick(); }, value => { stats = value || {}; }, () => { pending = ""; answer.text.replaceChildren(); });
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
    const restoreFocus = document.activeElement === document.body || $("composer").contains(document.activeElement);
    setBusy(false);
    resizeInput();
    if (restoreFocus && !$("preferences").open && !document.querySelector("main").inert) input.focus();
  }
}
function syncSidebar() {
  const mobile = matchMedia("(max-width:720px)").matches;
  const sidebar = $("sidebar");
  const expanded = mobile ? sidebar.classList.contains("open") : !document.querySelector(".shell").classList.contains("collapsed");
  const drawerOpen = mobile && expanded;
  const moveFocus = !expanded && sidebar.contains(document.activeElement);
  document.querySelector("main").inert = drawerOpen;
  sidebar.inert = !expanded;
  $("backdrop").hidden = !drawerOpen;
  $("open-sidebar").setAttribute("aria-expanded", String(expanded));
  if (moveFocus) $("open-sidebar").focus();
}
function setSidebar(open) {
  const mobile = matchMedia("(max-width:720px)").matches;
  if (mobile) {
    $("sidebar").classList.toggle("open", open);
    syncSidebar();
  }
}
function applyTheme(theme) {
  $("appearance").value = theme;
  theme = ["light","dark"].includes(theme) ? theme : matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  document.documentElement.dataset.theme = theme;
  $("theme").textContent = theme === "dark" ? "☀︎" : "☾";
  $("theme").setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
  try { localStorage.setItem("ai-app-theme", $("appearance").value); } catch {}
}
$("new-chat").addEventListener("click", newChat);
$("search").addEventListener("input", renderHistory);
$("composer").addEventListener("submit", submit);
$("stop").addEventListener("click", () => state.controller?.abort());
$("open-sidebar").addEventListener("click", () => {
  document.querySelector(".shell").classList.remove("collapsed");
  setSidebar(true);
  syncSidebar();
  $("close-sidebar").focus();
});
$("close-sidebar").addEventListener("click", () => {
  if (matchMedia("(min-width:721px)").matches) document.querySelector(".shell").classList.add("collapsed");
  setSidebar(false);
  syncSidebar();
  $("open-sidebar").focus();
});
$("backdrop").addEventListener("click", () => setSidebar(false));
document.addEventListener("keydown", event => { if (event.key === "Escape" && !$("preferences").open) setSidebar(false); });
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && ($("enter-mode").value === "enter" || event.ctrlKey || event.metaKey) && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
document.querySelectorAll("[data-prompt]").forEach(el => el.addEventListener("click", () => {
  input.value = el.dataset.prompt;
  resizeInput();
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
  applyTheme(localStorage.getItem("ai-app-theme") || "system");
} catch { applyTheme("system"); }
function resizeInput() {
  input.style.height = "auto";
  input.style.height = Math.max(46, Math.min(180, input.scrollHeight)) + "px";
}
input.addEventListener("input", resizeInput);
window.addEventListener("resize", resizeInput, {passive:true});
$("appearance").onchange = () => applyTheme($("appearance").value);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if ($("appearance").value === "system") applyTheme("system");
});
function updateProfile() {
  const name = $("display-name").value.trim();
  $("greeting").textContent = name ? "Hello, " + name + "." : "What can I help with?";
  $("profile").textContent = name || "My workspace";
  document.querySelector(".avatar").textContent = Array.from(name)[0]?.toUpperCase() || "A";
}
for (const id of ["display-name", "enter-mode"]) {
  try { $(id).value = localStorage.getItem("ai-app-" + id) ?? $(id).value; } catch {}
  $(id).addEventListener("input", () => {
    try { localStorage.setItem("ai-app-" + id, $(id).value); } catch {}
    updateProfile();
  });
}
updateProfile();
$("settings").onclick = () => {
  $("model-summary").textContent = [$("provider").textContent, state.models.join(", ")].filter(Boolean).join(" · ");
  $("preferences").showModal();
};
matchMedia("(max-width:720px)").addEventListener("change", () => {
  $("sidebar").classList.remove("open");
  syncSidebar();
});
syncSidebar();
let attachment = null, fileVersion = 0;
function clearAttachment() {
  fileVersion++;
  attachment = null;
  $("file").value = "";
  $("remove-file").hidden = true;
  input.required = true;
}
$("file").onchange = async () => {
  const file = $("file").files[0], version = ++fileVersion;
  if (!file) return;
  if (file.size > 48000) { clearAttachment(); status("Choose a text file under 48 KB.", true); return; }
  try {
    const text = await file.text();
    if (version !== fileVersion) return;
    if (!text.trim() || text.includes("\u0000") || text.length > 11900) throw Error("Choose a shorter plain-text file.");
    attachment = {name:file.name, text};
    input.required = false;
    $("remove-file").textContent = file.name + " ×";
    $("remove-file").hidden = false;
  } catch (error) { clearAttachment(); status(error.message, true); }
};
$("remove-file").onclick = clearAttachment;
$("attach").onclick = () => $("file").click();
window.addEventListener("workspace-project", () => { if (!state.busy) { newChat(); refresh().catch(e=>status(e.message,true)); } });
window.addEventListener("workspace-sync", async () => {
  if(state.busy)return;
  const seq=state.loadId, id=state.selected;
  try {
    await refresh();
    if(id && state.selected===id && state.loadId===seq && !state.busy){
      if(!state.chats.some(c=>c.id===id)){newChat();return}
      const chat=await api("/api/chats/"+id);
      if(state.loadId===seq && !state.busy)showChat(chat);
    }
    if(!state.busy)await loadModels();
  } catch(error){status(error.message,true)}
});
updateControls();
resizeInput();
checkConnection();
setInterval(checkConnection, 8000);
