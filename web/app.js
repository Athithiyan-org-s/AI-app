"use strict";

const state = {
  chats: [],
  selected: null,
  busy: false,
  controller: null,
  healthController: null,
  loadId: 0,
  online: false,
  models: [],
  chatModels: [],
  embeddingModels: [],
  loadedModels: [],
  tunnelStatus: "",
  execution: "",
  config: null,
  modelLoading: false,
  lastSelectedModel: "",
  generationPhase: "",
  lastOutcome: "",
  fork: null,
  reconnectTimer: 0,
  reconnectAttempt: 0,
  drafts: new Map(),
  statsMap: new Map(),
  deletedChatIds: new Set(),
  cancelReason: "",
  interruptedReason: "",
  thinkingEffort: 0
};

const $ = id => document.getElementById(id);
const history = $("history");
const messages = $("messages");
const input = $("message");

function status(text, error = false, announcement = text) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
  const live = $("status-announcement");
  if (live.textContent !== announcement) live.textContent = announcement;
let activeMenu = null;
let openStatsAnchor = null;
let lastModalTrigger = null;
let thinkingPanelSeq = 0;
let activeThinkingTimers = new Set();
let toastTimer = 0;
const deleteDialogState = {
  chat: null,
  trigger: null,
  deleting: false,
  previewSeq: 0
};

// Image references in persisted user messages are internal metadata, not prompt text.
const TFM_IMAGE_REF = /\n\n\[TFM_IMAGE:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\]$/i;
function displayImageMessage(content, note = true) {
  return String(content || "").replace(TFM_IMAGE_REF, note ? "\n\n[Image attached]" : "");
}

function displayChatTitle(title) {
  return String(title || "").replace(/\s*\[TFM_IMAGE:[^\n]*$/i, "").trim();
}

function formatModelName(raw) {
  if (!raw) return "TFM-8B";
  if (/^tfm-8b(?::latest)?$/i.test(raw)) return "TFM-8B";
  return raw.replace(/:latest$/i, "");
}

function mergeContinuationText(base, addition) {
  const head = String(base || "");
  const tail = String(addition || "");
  if (!head) return tail;
  if (!tail) return head;
  if (tail.startsWith(head)) return tail;
  const maxOverlap = Math.min(head.length, tail.length, 480);
  let overlapLen = 0;
  for (let len = maxOverlap; len >= 16; len--) {
    if (head.slice(-len) === tail.slice(0, len)) {
      overlapLen = len;
      break;
    }
  }
  let cleanNext = overlapLen > 0 ? tail.slice(overlapLen) : tail;
  const baseLines = head.trimEnd().split(/\r?\n/);
  const lastBaseLine = baseLines[baseLines.length - 1]?.trim();
  const nextLines = cleanNext.replace(/^\r?\n+/, "").split(/\r?\n/);
  if (lastBaseLine && lastBaseLine.length >= 8 && nextLines[0]?.trim() === lastBaseLine) {
    cleanNext = nextLines.slice(1).join("\n");
  }
  if (!cleanNext) return head;
  const baseEndsNewline = /[\r\n]$/.test(head);
  const baseEndsWordOrPunct = /[A-Za-z0-9\\})*_`|]$/.test(head);
  const nextStartsSpaceOrNewline = /^[\s\r\n.,;:!?)]/.test(cleanNext);
  if (!baseEndsNewline && baseEndsWordOrPunct && !nextStartsSpaceOrNewline && /^\s*[|#-]\s/.test(cleanNext)) {
    return head + "\n" + cleanNext;
  }
  return head + cleanNext;
}

function describeIncompleteStats(stats) {
  if (!stats || typeof stats !== "object") return null;
  const term = String(stats.termination_reason || stats.error_code || "");
  const doneReason = String(stats.done_reason || "");
  if (stats.truncated || doneReason === "length" || term === "token_budget_exhausted") {
    return {
      isIncomplete: true,
      canContinue: true,
      label: "Reached the generation token limit before finishing. Click Continue response to complete the rest."
    };
  }
  if (stats.interrupted || term === "stream_interrupted" || term === "stream_idle_timeout" || term === "edge_budget_exceeded" || term === "timeout" || term === "cold_start_timeout") {
    return {
      isIncomplete: true,
      canContinue: true,
      label: "Response was interrupted before finishing. You can Continue response from here or Retry response."
    };
  }
  return null;
}

function announceSr(text) {
  const region = $("sr-status");
  if (!region || !text) return;
  region.textContent = "";
  requestAnimationFrame(() => {
    region.textContent = text;
  });
}

function showToast(text, tone = "info") {
  const toast = $("toast");
  if (!toast || !text) return;
  clearTimeout(toastTimer);
  toast.textContent = text;
  toast.classList.remove("is-error");
  if (tone === "error") toast.classList.add("is-error");
  toast.hidden = false;
  announceSr(text);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 4200);
}

function trapDialogFocus(dialogEl, event) {
  if (!dialogEl || event.key !== "Tab") return;
  const focusables = [...dialogEl.querySelectorAll("button, input, select, textarea, a[href]")]
    .filter(el => !el.disabled && !el.hidden && el.offsetParent !== null);
  if (!focusables.length) return;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}
function status(text, tone = false) {
  const banner = $("status");
  banner.textContent = text || "";
  banner.classList.remove("error", "warning");
  if (tone === "warning") banner.classList.add("warning");
  else if (tone) banner.classList.add("error");
  banner.hidden = !text;
}

async function api(path, options = {}) {
  const response = await (window.workspaceFetch || fetch)(path, options);
  const text = await response.text();
  let data = {};
  if (text) {
    try { data = JSON.parse(text); } catch { data = { error: text }; }
  }
  if (!response.ok) {
    const err = new Error(data.error || ("Request failed (" + response.status + ")"));
    err.code = data.code || "";
    err.httpStatus = response.status;
    throw err;
  }
  return data;
}

function json(method, value, signal) {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: value === undefined ? undefined : JSON.stringify(value),
    signal
  };
}

function makeActionBtn(labelText, ariaLabel, onClick, className = "action-btn") {
  const el = document.createElement("button");
  el.type = "button";
  el.className = className;
  el.textContent = labelText;
  el.setAttribute("aria-label", ariaLabel);
  el.addEventListener("click", onClick);
  return el;
}

function makeSvgIcon(pathD, viewBox = "0 0 24 24", size = 20) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.9");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  for (const d of pathD) {
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}

function createMarkSvg(size = 14) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("x", "3.5");
  rect.setAttribute("y", "3.5");
  rect.setAttribute("width", "17");
  rect.setAttribute("height", "17");
  rect.setAttribute("rx", "4.5");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", "M8.5 9h7M12 9v7");
  svg.append(rect, path);
  return svg;
}

let pinned = new Set();
try {
  const saved = JSON.parse(localStorage.getItem("ai-app-pins") || "[]");
  if (Array.isArray(saved)) pinned = new Set(saved);
} catch {}

const THINKING_EFFORTS = [
  { value: "auto", label: "Auto", description: "Automatically selects effort for text requests." },
  { value: "low", label: "Low", description: "Fast responses without extended thinking." },
  { value: "medium", label: "Medium", description: "Balanced reasoning using the standard mode." },
  { value: "high", label: "High", description: "Deep reasoning using the highest available mode." }
];

function setThinkingEffortOpen(open, restoreFocus = false) {
  const popover = $("thinking-effort-popover");
  const button = $("thinking-effort-button");
  if (!popover || !button) return;
  popover.hidden = !open;
  button.setAttribute("aria-expanded", String(open));
  if (open) $("thinking-effort-range")?.focus();
  else if (restoreFocus && !button.disabled) button.focus();
}

function renderThinkingEffort() {
  const item = THINKING_EFFORTS[state.thinkingEffort];
  const range = $("thinking-effort-range");
  const button = $("thinking-effort-button");
  if (!range || !button) return;
  range.value = String(state.thinkingEffort);
  range.setAttribute("aria-valuetext", item.label);
  $("thinking-effort-title").textContent = item.label;
  $("thinking-effort-note").textContent = item.description;
  $("thinking-effort-track").style.setProperty("--effort-progress", (state.thinkingEffort / (THINKING_EFFORTS.length - 1) * 100) + "%");
  button.textContent = state.thinkingEffort === 0 ? "Thinking effort" : item.label;
  button.setAttribute("aria-label", "Thinking effort: " + item.label);
}

function initThinkingEffort() {
  const control = $("thinking-effort-control");
  const range = $("thinking-effort-range");
  const button = $("thinking-effort-button");
  if (!control || !range || !button || !window.workspaceFetch) return;
  control.hidden = false;
  renderThinkingEffort();
  button.addEventListener("click", () => {
    const open = $("thinking-effort-popover").hidden;
    closeFloatingMenus();
    if (open && !state.busy) setThinkingEffortOpen(true);
  });
  range.addEventListener("input", () => {
    const index = Number(range.value);
    if (!Number.isInteger(index) || !THINKING_EFFORTS[index]) return;
    state.thinkingEffort = index;
    renderThinkingEffort();
  });
  range.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      setThinkingEffortOpen(false, true);
    }
  });
}

function closeFloatingMenus() {
  setThinkingEffortOpen(false);
  if (activeMenu) {
    const { menu, anchor } = activeMenu;
    menu.remove();
    anchor?.closest(".chat-item")?.classList.remove("menu-open");
    anchor?.setAttribute("aria-expanded", "false");
    activeMenu = null;
  }
  const connPopover = $("connection-popover");
  if (connPopover && !connPopover.hidden) {
    connPopover.hidden = true;
    $("connection")?.setAttribute("aria-expanded", "false");
    $("provider")?.setAttribute("aria-expanded", "false");
  }
  if (openStatsAnchor) {
    const pop = openStatsAnchor.querySelector(".stats-popover");
    const btn = openStatsAnchor.querySelector(".stats-trigger");
    if (pop) pop.hidden = true;
    btn?.setAttribute("aria-expanded", "false");
    openStatsAnchor = null;
  }
}

async function togglePin(id) {
  if (window.workspaceFetch) {
    try {
      await api("/api/chats/" + id, json("PATCH", { pinned: !pinned.has(id) }));
      await refresh();
    } catch (error) {
      status(error.message, true);
    }
    return;
  }
  if (pinned.has(id)) pinned.delete(id);
  else pinned.add(id);
  try { localStorage.setItem("ai-app-pins", JSON.stringify([...pinned])); } catch {}
  renderHistory();
}

function chatBucketLabel(chat, bounds) {
  if (pinned.has(chat.id)) return "Pinned";
  const stamp = Date.parse(chat.updated_at || chat.created_at || "");
  if (!Number.isFinite(stamp)) return "Today";
  if (stamp >= bounds.today) return "Today";
  if (stamp >= bounds.yesterday) return "Yesterday";
  if (stamp >= bounds.week) return "Previous 7 days";
  if (stamp >= bounds.month) return "Previous 30 days";
  return "Older";
}

function beginInlineRename(row, chat) {
  const btn = row.querySelector(".chat-name");
  if (!btn) return;
  const field = document.createElement("input");
  field.type = "text";
  field.className = "chat-rename-input";
  field.value = displayChatTitle(chat.title);
  field.maxLength = 120;
  field.setAttribute("aria-label", "Rename conversation");
  btn.replaceWith(field);
  field.focus();
  field.select();

  let done = false;
  const finish = async commit => {
    if (done) return;
    done = true;
    const nextTitle = field.value.trim();
    if (commit && nextTitle && nextTitle !== chat.title) {
      try {
        await api("/api/chats/" + chat.id, json("PATCH", { title: nextTitle }));
        await refresh();
        return;
      } catch (error) {
        status(error.message, true);
      }
    }
    renderHistory();
  };

  field.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      finish(true);
    } else if (event.key === "Escape") {
      event.preventDefault();
      finish(false);
    }
  });
  field.addEventListener("blur", () => finish(true));
}

function openChatMenu(anchor, row, chat) {
  const alreadyOpen = activeMenu && activeMenu.anchor === anchor;
  closeFloatingMenus();
  if (alreadyOpen) return;

  const menu = document.createElement("div");
  menu.className = "chat-menu";
  menu.setAttribute("role", "menu");
  menu.setAttribute("aria-label", "Conversation options");

  const pinItem = document.createElement("button");
  pinItem.type = "button";
  pinItem.setAttribute("role", "menuitem");
  pinItem.textContent = pinned.has(chat.id) ? "★  Remove favorite" : "☆  Favorite";
  pinItem.addEventListener("click", () => {
    closeFloatingMenus();
    togglePin(chat.id);
  });

  const renameItem = document.createElement("button");
  renameItem.type = "button";
  renameItem.setAttribute("role", "menuitem");
  renameItem.textContent = "✎  Rename";
  renameItem.addEventListener("click", () => {
    closeFloatingMenus();
    beginInlineRename(row, chat);
  });

  const deleteItem = document.createElement("button");
  deleteItem.type = "button";
  deleteItem.className = "danger-item";
  deleteItem.setAttribute("role", "menuitem");
  deleteItem.textContent = "⌫  Delete";
  deleteItem.addEventListener("click", () => {
    closeFloatingMenus();
    openDeleteChatDialog(chat, anchor);
  });

  menu.append(pinItem, renameItem, deleteItem);
  document.body.append(menu);

  const rect = anchor.getBoundingClientRect();
  const menuW = 172;
  const left = Math.min(Math.max(8, rect.left), window.innerWidth - menuW - 8);
  const top = Math.min(rect.bottom + 4, window.innerHeight - 132);
  menu.style.left = left + "px";
  menu.style.top = top + "px";

  row.classList.add("menu-open");
  anchor.setAttribute("aria-expanded", "true");
  activeMenu = { menu, anchor };

  const items = [pinItem, renameItem, deleteItem];
  items[0].focus();
  menu.addEventListener("keydown", event => {
    const idx = items.indexOf(document.activeElement);
    if (event.key === "ArrowDown") {
      event.preventDefault();
      items[(idx + 1) % items.length].focus();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      items[(idx - 1 + items.length) % items.length].focus();
    } else if (event.key === "Escape") {
      event.preventDefault();
      closeFloatingMenus();
      anchor.focus();
    }
  });
}

function renderHistory() {
  const focused = history.contains(document.activeElement) ? document.activeElement : null;
  const focusedChat = focused?.dataset.chatId;
  const focusedAction = focused?.dataset.chatAction;
  history.replaceChildren();
  closeFloatingMenus();
  const query = $("search").value.trim().toLowerCase();
  const activeChat = state.chats.find(c => c.id === state.selected);
  $("topic").textContent = displayChatTitle(activeChat?.title) || "New chat";
  $("topic").title = displayChatTitle(activeChat?.title) || "New chat";
  if ($("header-delete-chat")) {
    $("header-delete-chat").hidden = !activeChat;
  }

  history.replaceChildren();
  const todayStart = new Date();
  todayStart.setHours(0, 0, 0, 0);
  const dayMs = 86400000;
  const bounds = {
    today: todayStart.getTime(),
    yesterday: todayStart.getTime() - dayMs,
    week: todayStart.getTime() - 7 * dayMs,
    month: todayStart.getTime() - 30 * dayMs
  };

  const groups = new Map([
    ["Pinned", []],
    ["Today", []],
    ["Yesterday", []],
    ["Previous 7 days", []],
    ["Previous 30 days", []],
    ["Older", []]
  ]);

  const items = state.chats.filter(c => !query || displayChatTitle(c.title).toLowerCase().includes(query));
  for (const chat of items) {
    groups.get(chatBucketLabel(chat, bounds)).push(chat);
  }

  for (const [label, list] of groups) {
    if (!list.length) continue;
    const heading = document.createElement("div");
    heading.className = "group-title";
    heading.textContent = label;
    history.append(heading);

    for (const chat of list) {
      const row = document.createElement("div");
      row.className = "chat-item" + (state.selected === chat.id ? " active" : "");
      row.dataset.chatId = chat.id;

      const selectBtn = document.createElement("button");
      selectBtn.type = "button";
      selectBtn.className = "chat-name";
      selectBtn.title = displayChatTitle(chat.title) || "Untitled conversation";
      if (state.selected === chat.id) selectBtn.setAttribute("aria-current", "true");
      selectBtn.addEventListener("click", () => selectChat(chat.id));

      if (pinned.has(chat.id)) {
        const star = document.createElement("span");
        star.className = "chat-pin-badge";
        star.setAttribute("aria-label", "Favorite");
        star.textContent = "★";
        selectBtn.append(star);
      }

      const titleSpan = document.createElement("span");
      titleSpan.className = "chat-title-text";
      titleSpan.textContent = displayChatTitle(chat.title) || "New chat";
      selectBtn.append(titleSpan);

      const moreBtn = document.createElement("button");
      moreBtn.type = "button";
      moreBtn.className = "chat-more";
      moreBtn.textContent = "⋮";
      moreBtn.setAttribute("aria-label", "More options for " + (displayChatTitle(chat.title) || "conversation"));
      moreBtn.setAttribute("aria-haspopup", "menu");
      moreBtn.setAttribute("aria-expanded", "false");
      moreBtn.addEventListener("click", event => {
        event.stopPropagation();
        openChatMenu(moreBtn, row, chat);
      });

      row.append(selectBtn, moreBtn);
      history.append(row);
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
  }

  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "empty-history";
    empty.textContent = query ? "No matching conversations." : "No saved conversations yet.";
    history.append(empty);
  }
  if (focusedChat && focusedAction) {
    const replacement = Array.from(history.querySelectorAll("button")).find(el =>
      el.dataset.chatId === focusedChat && el.dataset.chatAction === focusedAction && !el.disabled);
    (replacement || $("search")).focus({preventScroll:true});
  }
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
    if (btn) {
      const orig = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = orig; }, 1500);
    } else {
      status("Copied to clipboard.");
    }
  } catch {
    status("Clipboard unavailable. Select text manually to copy.", true);
  }
}

async function refresh() {
  state.chats = (await api("/api/chats")).chats || [];
  if (window.workspaceFetch) {
    pinned = new Set(state.chats.filter(c => c.pinned).map(c => c.id));
  }
  renderHistory();
}

let follow = true;
const transcript = $("transcript");
transcript.addEventListener("scroll", () => {
  follow = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 72;
  $("jump").hidden = follow;
});
$("jump").addEventListener("click", () => {
  follow = true;
  scrollEnd();
});
function scrollEnd() {
  transcript.scrollTop = transcript.scrollHeight;
}

function formatBytesLabel(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

const ARTIFACT_STATUS_LABELS = {
  preparing: "Preparing content",
  generating: "Generating file",
  saving: "Saving file",
  ready: "File ready",
  failed: "Generation failed"
};

let activePreviewUrl = "";
let activePreviewArtifact = null;

function revokePreviewUrl() {
  if (activePreviewUrl) {
    URL.revokeObjectURL(activePreviewUrl);
    activePreviewUrl = "";
  }
  activePreviewArtifact = null;
  if ($("preview-frame")) $("preview-frame").src = "about:blank";
}

async function fetchArtifactBlob(artifact) {
  const fetcher = window.workspaceFetch || fetch;
  const res = await fetcher("/api/artifacts/" + artifact.id + "/download", { method: "GET" });
  if (!res.ok) {
    const errPayload = await res.json().catch(() => ({}));
    throw new Error(errPayload.error || "Unable to download file.");
  }
  return await res.blob();
}

async function downloadArtifact(artifact, triggerBtn) {
  if (!artifact?.id) return;
  const orig = triggerBtn?.textContent || "Download";
  try {
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Downloading…";
    }
    const blob = await fetchArtifactBlob(artifact);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = artifact.filename || "document.pdf";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  } catch (error) {
    status(error.message || "Download failed.", true);
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = artifact.status !== "ready";
      triggerBtn.textContent = orig;
    }
  }
}

async function previewArtifact(artifact, triggerBtn) {
  if (!artifact?.id) return;
  const orig = triggerBtn?.textContent || "Preview";
  try {
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Loading…";
    }
    const blob = await fetchArtifactBlob(artifact);
    revokePreviewUrl();
    const pdfBlob = new Blob([blob], { type: artifact.mime_type || "application/pdf" });
    activePreviewUrl = URL.createObjectURL(pdfBlob);
    activePreviewArtifact = artifact;

    $("preview-title").textContent = artifact.filename || "Document Preview";
    const metaParts = [
      String(artifact.format || "pdf").toUpperCase(),
      formatBytesLabel(artifact.size_bytes),
      artifact.page_count ? artifact.page_count + (artifact.page_count === 1 ? " page" : " pages") : ""
    ].filter(Boolean);
    $("preview-meta").textContent = metaParts.join(" · ");
    $("preview-frame").src = activePreviewUrl;
    $("artifact-preview").showModal();
  } catch (error) {
    status(error.message || "Preview failed.", true);
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = artifact.status !== "ready";
      triggerBtn.textContent = orig;
    }
  }
}

function createArtifactCard(initial) {
  const card = document.createElement("div");
  card.className = "artifact-card";
  card.setAttribute("role", "region");

  const main = document.createElement("div");
  main.className = "artifact-main";

  const icon = document.createElement("div");
  icon.className = "artifact-icon";
  icon.append(makeSvgIcon(["M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z", "M14 2v6h6"], "0 0 24 24", 18));
  const fmtBadge = document.createElement("span");
  icon.append(fmtBadge);

  const info = document.createElement("div");
  info.className = "artifact-info";
  const nameEl = document.createElement("div");
  nameEl.className = "artifact-name";

  const meta = document.createElement("div");
  meta.className = "artifact-meta";
  const sizeSpan = document.createElement("span");
  const pagesSpan = document.createElement("span");
  const statusPill = document.createElement("span");
  meta.append(sizeSpan, pagesSpan, statusPill);

  info.append(nameEl, meta);
  main.append(icon, info);

  const actions = document.createElement("div");
  actions.className = "artifact-actions";

  let currentArtifact = null;

  const previewBtn = document.createElement("button");
  previewBtn.type = "button";
  previewBtn.className = "artifact-btn";
  previewBtn.textContent = "Preview";
  previewBtn.addEventListener("click", () => currentArtifact && previewArtifact(currentArtifact, previewBtn));

  const downloadBtn = document.createElement("button");
  downloadBtn.type = "button";
  downloadBtn.className = "artifact-btn primary";
  downloadBtn.textContent = "Download";
  downloadBtn.addEventListener("click", () => currentArtifact && downloadArtifact(currentArtifact, downloadBtn));

  actions.append(previewBtn, downloadBtn);
  card.append(main, actions);

  const update = data => {
    currentArtifact = { ...(currentArtifact || {}), ...data };
    const st = data.status && ARTIFACT_STATUS_LABELS[data.status] ? data.status : (data.state && ARTIFACT_STATUS_LABELS[data.state] ? data.state : "ready");
    const fmt = String(data.format || "pdf").toUpperCase();
    fmtBadge.textContent = fmt;
    nameEl.textContent = data.filename || ("document." + fmt.toLowerCase());
    nameEl.title = nameEl.textContent;
    card.setAttribute("aria-label", nameEl.textContent + " artifact");

    const sizeText = formatBytesLabel(data.size_bytes);
    sizeSpan.textContent = sizeText ? fmt + " · " + sizeText : fmt;
    if (Number.isFinite(data.page_count) && data.page_count > 0) {
      pagesSpan.textContent = data.page_count + (data.page_count === 1 ? " page" : " pages");
      pagesSpan.hidden = false;
    } else {
      pagesSpan.textContent = "";
      pagesSpan.hidden = true;
    }

    statusPill.className = "artifact-status is-" + st;
    statusPill.textContent = ARTIFACT_STATUS_LABELS[st] || data.status || "Ready";
    if (st === "failed" && data.error) {
      statusPill.title = data.error;
    }

    const ready = st === "ready" && Boolean(data.id);
    downloadBtn.disabled = !ready;
    previewBtn.hidden = fmt !== "PDF";
    previewBtn.disabled = !ready;
  };

  update(initial);
  return { element: card, update };
}

function formatSecondsLabel(ms) {
  if (!Number.isFinite(ms) || ms <= 0) return "";
  if (ms < 1000) return "less than 1 second";
  const secs = Math.round(ms / 1000);
  return secs + (secs === 1 ? " second" : " seconds");
}

function buildStatsEntries(rawStats) {
  if (!rawStats || typeof rawStats !== "object") return [];
  const rows = [];
  const modeVal = rawStats.mode || rawStats.reasoning_mode || rawStats.resolved_mode;
  if (modeVal) rows.push(["Response mode", String(modeVal)]);
  const modelVal = rawStats.model || rawStats.model_name;
  if (modelVal) rows.push(["Model", formatModelName(String(modelVal))]);
  if (rawStats.skipped_thinking === true) {
    rows.push(["Thinking", "Skipped"]);
  } else if (Number.isFinite(rawStats.thinking_ms) && rawStats.thinking_ms > 0) {
    rows.push(["Thinking", (rawStats.thinking_ms / 1000).toFixed(2) + " s"]);
  }
  if (Number.isFinite(rawStats.first_thinking_ms) && rawStats.first_thinking_ms > 0) {
    rows.push(["First thinking", rawStats.first_thinking_ms + " ms"]);
  }
  if (Number.isFinite(rawStats.first_answer_ms) && rawStats.first_answer_ms > 0) {
    rows.push(["First answer token", rawStats.first_answer_ms + " ms"]);
  } else if (Number.isFinite(rawStats.ttft_ms) && rawStats.ttft_ms > 0) {
    rows.push(["First token", rawStats.ttft_ms + " ms"]);
  }
  if (Number.isFinite(rawStats.load_duration_ms) && rawStats.load_duration_ms > 0) {
    rows.push(["Model load", rawStats.load_duration_ms + " ms"]);
  }
  if (Number.isFinite(rawStats.prompt_eval_duration_ms) && rawStats.prompt_eval_duration_ms > 0) {
    rows.push(["Prompt eval", rawStats.prompt_eval_duration_ms + " ms"]);
  }
  if (Number.isFinite(rawStats.answer_ms) && rawStats.answer_ms > 0) {
    rows.push(["Answer generation", (rawStats.answer_ms / 1000).toFixed(2) + " s"]);
  } else if (Number.isFinite(rawStats.generation_ms) && rawStats.generation_ms > 0) {
    rows.push(["Generation", (rawStats.generation_ms / 1000).toFixed(2) + " s"]);
  }
  if (Number.isFinite(rawStats.total_ms) && rawStats.total_ms > 0) {
    rows.push(["Total duration", (rawStats.total_ms / 1000).toFixed(2) + " s"]);
  } else if (Number.isFinite(rawStats.total_duration) && rawStats.total_duration > 0) {
    rows.push(["Total duration", (rawStats.total_duration / 1e9).toFixed(2) + " s"]);
  } else if (Number.isFinite(rawStats.duration_ms) && rawStats.duration_ms > 0) {
    rows.push(["Total duration", (rawStats.duration_ms / 1000).toFixed(2) + " s"]);
  }
  if (Number.isFinite(rawStats.render_ms) && rawStats.render_ms > 0) {
    rows.push(["PDF render", rawStats.render_ms + " ms"]);
  }
  if (Number.isFinite(rawStats.upload_ms) && rawStats.upload_ms > 0) {
    rows.push(["Storage upload", rawStats.upload_ms + " ms"]);
  }
  if (Number.isFinite(rawStats.app_overhead_ms) && rawStats.app_overhead_ms >= 0) {
    rows.push(["App overhead", rawStats.app_overhead_ms + " ms"]);
  }
  if (Number.isFinite(rawStats.eval_count) && rawStats.eval_count > 0) {
    rows.push(["Generated tokens", String(rawStats.eval_count)]);
  }
  if (Number.isFinite(rawStats.tokens_per_sec) && rawStats.tokens_per_sec > 0) {
    rows.push(["Speed", Number(rawStats.tokens_per_sec).toFixed(1) + " tok/s"]);
  } else if (Number.isFinite(rawStats.eval_duration) && rawStats.eval_duration > 0 && Number.isFinite(rawStats.eval_count) && rawStats.eval_count > 0) {
    rows.push(["Speed", (rawStats.eval_count * 1e9 / rawStats.eval_duration).toFixed(1) + " tok/s"]);
  }
  if (rawStats.done_reason) {
    rows.push(["Done reason", String(rawStats.done_reason)]);
  }
  if (rawStats.termination_reason) {
    rows.push(["Outcome", String(rawStats.termination_reason)]);
  }
  if (rawStats.last_event_type) {
    rows.push(["Last stream event", String(rawStats.last_event_type)]);
  }
  return rows;
}

function createStatsWidget(stats) {
  const entries = buildStatsEntries(stats);
  if (!entries.length) return null;

  const anchor = document.createElement("div");
  anchor.className = "stats-anchor";

  const trigger = makeActionBtn("ⓘ Stats", "Generation statistics", event => {
    event.stopPropagation();
    const isOpen = !popover.hidden;
    closeFloatingMenus();
    if (!isOpen) {
      popover.hidden = false;
      trigger.setAttribute("aria-expanded", "true");
      openStatsAnchor = anchor;
    }
  }, "action-btn stats-trigger");
  trigger.setAttribute("aria-expanded", "false");

  const popover = document.createElement("div");
  popover.className = "popover stats-popover";
  popover.setAttribute("role", "dialog");
  popover.setAttribute("aria-label", "Generation statistics");
  popover.hidden = true;

  for (const [k, v] of entries) {
    const row = document.createElement("div");
    row.className = "popover-row";
    const span = document.createElement("span");
    span.textContent = k;
    const strong = document.createElement("strong");
    strong.textContent = v;
    row.append(span, strong);
    popover.append(row);
  }

  anchor.append(trigger, popover);
  return anchor;
}

function clearAllThinkingTimers() {
  for (const id of activeThinkingTimers) clearInterval(id);
  activeThinkingTimers.clear();
}

function createThinkingPanel(options = {}) {
  const seq = ++thinkingPanelSeq;
  const bodyId = "thinking-body-" + seq;
  const panel = document.createElement("div");
  panel.className = "thinking-panel";
  panel.dataset.state = options.phase || "preparing";
  panel.hidden = options.visible === false;

  const header = document.createElement("div");
  header.className = "thinking-header";

  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "thinking-toggle";
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-controls", bodyId);

  const labelEl = document.createElement("span");
  labelEl.className = "thinking-label";
  labelEl.textContent = options.label || "Preparing response...";

  const elapsedEl = document.createElement("span");
  elapsedEl.className = "thinking-elapsed";
  elapsedEl.hidden = true;

  const chevron = makeSvgIcon(["M6 9l6 6 6-6"], "0 0 24 24", 14);
  chevron.classList.add("thinking-chevron");

  toggle.append(labelEl, elapsedEl, chevron);

  const skipBtn = document.createElement("button");
  skipBtn.type = "button";
  skipBtn.className = "thinking-skip";
  skipBtn.textContent = "Skip";
  skipBtn.title = "Cancel extended thinking and switch to a concise answer";
  skipBtn.setAttribute("aria-label", "Skip extended thinking and answer concisely");
  skipBtn.hidden = true;

  header.append(toggle, skipBtn);

  const body = document.createElement("div");
  body.id = bodyId;
  body.className = "thinking-body";
  body.hidden = true;

  const list = document.createElement("ul");
  list.className = "thinking-activities";
  body.append(list);

  panel.append(header, body);

  let expanded = Boolean(options.expanded);
  let phase = options.phase || "preparing";
  let thinkEnabled = Boolean(options.thinkEnabled);
  let skippable = Boolean(options.skippable);
  let skipping = false;
  let thinkingStartAt = null;
  let measuredThinkingMs = Number.isFinite(options.thinkingMs) && options.thinkingMs > 0 ? options.thinkingMs : null;
  let tickerId = 0;
  let activities = [];
  let skipHandler = typeof options.onSkip === "function" ? options.onSkip : null;

  const stopTicker = () => {
    if (tickerId) {
      clearInterval(tickerId);
      activeThinkingTimers.delete(tickerId);
      tickerId = 0;
    }
  };

  const renderActivities = () => {
    list.replaceChildren();
    for (const item of activities) {
      const li = document.createElement("li");
      li.className = "thinking-activity-item";
      const dot = document.createElement("span");
      dot.className = "thinking-activity-dot";
      dot.setAttribute("aria-hidden", "true");
      const text = document.createElement("span");
      text.textContent = item;
      li.append(dot, text);
      list.append(li);
    }
    const hasDetails = activities.length > 0;
    chevron.hidden = !hasDetails;
    toggle.disabled = !hasDetails;
    if (!hasDetails && expanded) {
      expanded = false;
    }
    body.hidden = !expanded || !hasDetails;
    toggle.setAttribute("aria-expanded", String(expanded && hasDetails));
    panel.classList.toggle("is-expanded", expanded && hasDetails);
  };

  const syncElapsed = () => {
    if (phase === "thinking" && thinkingStartAt !== null) {
      const elapsedSec = Math.floor((Date.now() - thinkingStartAt) / 1000);
      if (elapsedSec >= 1) {
        elapsedEl.textContent = elapsedSec + "s";
        elapsedEl.hidden = false;
      } else {
        elapsedEl.hidden = true;
      }
      return;
    }
    elapsedEl.hidden = true;
  };

  toggle.addEventListener("click", () => {
    if (!activities.length) return;
    expanded = !expanded;
    renderActivities();
  });

  skipBtn.addEventListener("click", () => {
    if (skipping || !skippable || !skipHandler) return;
    skipHandler();
  });

  if (Array.isArray(options.activities)) {
    for (const act of options.activities) {
      if (act && !activities.includes(act)) activities.push(act);
    }
  }
  renderActivities();

  return {
    element: panel,
    setOnSkip(fn) {
      skipHandler = fn;
    },
    getMeasuredThinkingMs() {
      if (measuredThinkingMs !== null) return measuredThinkingMs;
      if (thinkingStartAt !== null) return Math.max(0, Date.now() - thinkingStartAt);
      return null;
    },
    isExpanded() {
      return expanded;
    },
    setExpanded(nextExpanded) {
      expanded = Boolean(nextExpanded);
      renderActivities();
    },
    update(patch = {}) {
      if (typeof patch.visible === "boolean") panel.hidden = !patch.visible;
      if (typeof patch.thinkEnabled === "boolean") thinkEnabled = patch.thinkEnabled;
      if (typeof patch.compact === "boolean") panel.dataset.compact = patch.compact ? "true" : "false";
      if (typeof patch.skipping === "boolean") skipping = patch.skipping;
      if (typeof patch.skippable === "boolean") skippable = patch.skippable;
      if (Number.isFinite(patch.thinkingMs) && patch.thinkingMs > 0) measuredThinkingMs = patch.thinkingMs;

      if (Array.isArray(patch.activities)) {
        for (const a of patch.activities) {
          if (a && !activities.includes(a)) activities.push(a);
        }
      }
      if (typeof patch.activity === "string" && patch.activity && !activities.includes(patch.activity)) {
        activities.push(patch.activity);
      }

      if (patch.phase && patch.phase !== phase) {
        if (phase === "thinking" && patch.phase !== "thinking" && thinkingStartAt !== null && measuredThinkingMs === null) {
          measuredThinkingMs = Math.max(0, Date.now() - thinkingStartAt);
        }
        phase = patch.phase;
        panel.dataset.state = phase;
        if (phase === "thinking") {
          if (thinkingStartAt === null) thinkingStartAt = Date.now();
          stopTicker();
          tickerId = setInterval(syncElapsed, 1000);
          activeThinkingTimers.add(tickerId);
          announceSr("Thinking started");
        } else {
          stopTicker();
          if (phase === "loading") announceSr("Loading model");
          else if (phase === "generating") announceSr("Generating response");
        }
      }

      if (typeof patch.label === "string" && patch.label) {
        labelEl.textContent = patch.label;
      }

      const showSkip = !skipping &&
        skippable &&
        !["generating", "completed", "skipped", "failed", "cancelled"].includes(phase);
      skipBtn.hidden = !showSkip && !skipping;
      skipBtn.disabled = skipping || !showSkip;
      skipBtn.setAttribute("aria-disabled", String(skipBtn.disabled));
      skipBtn.textContent = skipping ? "Skipping..." : "Skip";

      syncElapsed();
      renderActivities();
    },
    complete({ thinkingMs = null, skippedThinking = false, think = thinkEnabled, finalActivities = null } = {}) {
      stopTicker();
      if (Array.isArray(finalActivities)) {
        for (const a of finalActivities) {
          if (a && !activities.includes(a)) activities.push(a);
        }
      }
      if (Number.isFinite(thinkingMs) && thinkingMs > 0) {
        measuredThinkingMs = thinkingMs;
      } else if (thinkingStartAt !== null && measuredThinkingMs === null) {
        measuredThinkingMs = Math.max(0, Date.now() - thinkingStartAt);
      }

      skipping = false;
      skippable = false;
      skipBtn.hidden = true;
      skipBtn.disabled = true;

      if (skippedThinking) {
        phase = "skipped";
        panel.dataset.state = "skipped";
        panel.dataset.compact = "false";
        panel.hidden = false;
        labelEl.textContent = "Skipped extended thinking · Answered concisely";
        announceSr("Answered concisely");
      } else if (think && measuredThinkingMs && measuredThinkingMs > 0) {
        phase = "completed";
        panel.dataset.state = "completed";
        panel.dataset.compact = "false";
        panel.hidden = false;
        const durLabel = "Thought for " + formatSecondsLabel(measuredThinkingMs);
        labelEl.textContent = durLabel;
        announceSr(durLabel);
      } else {
        phase = "completed";
        panel.dataset.state = "completed";
        panel.hidden = true;
      }
      elapsedEl.hidden = true;
      renderActivities();
    },
    fail(label, code = "") {
      stopTicker();
      if (thinkingStartAt !== null && measuredThinkingMs === null) {
        measuredThinkingMs = Math.max(0, Date.now() - thinkingStartAt);
      }
      skipping = false;
      skippable = false;
      skipBtn.hidden = true;
      skipBtn.disabled = true;
      phase = code === "cancelled" ? "cancelled" : "failed";
      panel.dataset.state = phase;
      panel.dataset.compact = "false";
      panel.hidden = false;
      labelEl.textContent = label || "Response interrupted.";
      elapsedEl.hidden = true;
      renderActivities();
    },
    destroy() {
      stopTicker();
    }
  };
}

function addMessage(role, content, options = {}) {
  const { render = true, thinking = false, thinkingStats = null, thinkingExpanded = false, onSkip = null } = options;
  $("welcome").hidden = true;

  const article = document.createElement("article");
  article.className = "message " + role;

  let thinkingPanel = null;
  if (role === "assistant") {
    const head = document.createElement("div");
    head.className = "assistant-head";

    const label = document.createElement("div");
    label.className = "assistant-label";
    const avatar = document.createElement("span");
    avatar.className = "assistant-avatar";
    avatar.append(createMarkSvg(14));
    const title = document.createElement("span");
    title.textContent = "ThinkFrame AI";
    label.append(avatar, title);

    head.append(label);
    article.append(head);

    if (thinking) {
      thinkingPanel = createThinkingPanel({ visible: true, phase: "preparing", label: "Preparing response...", onSkip });
      article.append(thinkingPanel.element);
    } else if (thinkingStats && (thinkingStats.skipped_thinking || (thinkingStats.thinking_ms > 0 && thinkingStats.think !== false))) {
      thinkingPanel = createThinkingPanel({
        visible: true,
        expanded: Boolean(thinkingExpanded),
        activities: Array.isArray(thinkingStats.activities) ? thinkingStats.activities : []
      });
      thinkingPanel.complete({
        thinkingMs: thinkingStats.thinking_ms,
        skippedThinking: Boolean(thinkingStats.skipped_thinking),
        think: thinkingStats.think !== false,
        finalActivities: thinkingStats.activities
      });
      article.append(thinkingPanel.element);
    }
  }

  const text = document.createElement("div");
  text.className = "message-text";
  if (role === "assistant" && render && window.renderMarkdown) {
    window.renderMarkdown(text, content, txt => copyText(txt));
  } else {
    text.textContent = content;
  }

  const artifactList = document.createElement("div");
  artifactList.className = "artifact-list";
  artifactList.hidden = true;

  const actions = document.createElement("div");
  actions.className = "msg-actions";

  article.append(text, artifactList, actions);
  messages.append(article);
  if (follow) scrollEnd();

  return {
    article,
    text,
    artifactList,
    actions,
    thinking: thinkingPanel,
    addArtifactCard(initialData) {
      const card = createArtifactCard(initialData);
      artifactList.append(card.element);
      artifactList.hidden = false;
      if (follow) scrollEnd();
      return card;
    },
    setThinking(visible, label = "Thinking...", patch = {}) {
      if (!thinkingPanel) return;
      thinkingPanel.update({ visible, label, ...patch });
    }
  };
}

function attachAssistantToolbar(entry, content, { canRetry = false, canContinue = false, retryLabel = "Regenerate", stats = null, incompleteNote = "" } = {}) {
  entry.actions.replaceChildren();
  const prevNote = entry.article.querySelector(".msg-incomplete-note");
  if (prevNote) prevNote.remove();
  if (incompleteNote) {
    const note = document.createElement("div");
    note.className = "msg-incomplete-note";
    note.textContent = incompleteNote;
    entry.article.insertBefore(note, entry.actions);
  }
  const copyBtn = makeActionBtn("Copy", "Copy response", () => copyText(content, copyBtn));
  entry.actions.append(copyBtn);

  if (canContinue && String(content || "").trim()) {
    const continueBtn = makeActionBtn(
      "Continue response",
      "Continue generating the remainder of this response",
      () => runGeneration(null, "continue"),
      "action-btn retry retry-emphasis"
    );
    entry.actions.append(continueBtn);
  }

  if (canRetry) {
    const retryBtn = makeActionBtn(
      retryLabel,
      retryLabel === "Retry response" ? "Retry interrupted response" : "Regenerate the last response",
      () => runGeneration(null, true),
      "action-btn retry" + (retryLabel === "Retry response" && !canContinue ? " retry-emphasis" : "")
    );
    entry.actions.append(retryBtn);
  }

  const statsEl = createStatsWidget(stats);
  if (statsEl) entry.actions.append(statsEl);
}

function showChat(chat, preserveScroll = false, interrupted = false, options = {}) {
  const prevTop = preserveScroll ? transcript.scrollTop : 0;
  const expandLastThinking = Boolean(options?.expandLastThinking);
  closeFloatingMenus();
  clearAllThinkingTimers();
  messages.replaceChildren();
  const list = chat.messages || [];
  $("welcome").hidden = Boolean(list.length);

  list.forEach((message, idx) => {
    const isLast = idx === list.length - 1;
    const statsKey = chat.id + ":" + (message.id || idx);
    const savedStats = message.stats || message.metadata || state.statsMap.get(statsKey) || null;
    const visibleContent = message.role === "user" ? displayImageMessage(message.content) : message.content;
    const entry = addMessage(message.role, visibleContent, {
      render: true,
      thinkingStats: message.role === "assistant" ? savedStats : null,
      thinkingExpanded: isLast && expandLastThinking
    });
    if (message.role === "user") {
      const copyBtn = makeActionBtn("Copy", "Copy message", () => copyText(displayImageMessage(message.content, false), copyBtn));
      entry.actions.append(copyBtn);
      if (message.id) {
        entry.actions.append(makeActionBtn("Edit in new chat", "Start a new chat from this message", () => {
          newChat();
          state.fork = { chat_id: chat.id, before_id: message.id };
          input.value = displayImageMessage(message.content, false);
          resizeInput();
          updateControls();
          input.focus();
          status(TFM_IMAGE_REF.test(message.content) ? "Editing in a new chat. Reattach the image to analyze it again." : "Editing in a new chat.");
        }));
      }
    } else if (message.role === "assistant") {
      if (Array.isArray(message.artifacts) && message.artifacts.length) {
        for (const artifact of message.artifacts) {
          entry.addArtifactCard(artifact);
        }
      }
      const isLast = idx === list.length - 1;
      const incompleteInfo = describeIncompleteStats(savedStats);
      const isIncompleteLast = isLast && (interrupted || Boolean(incompleteInfo?.isIncomplete));
      attachAssistantToolbar(entry, message.content, {
        canRetry: isLast,
        canContinue: Boolean(isLast && isIncompleteLast && String(message.content || "").trim()),
        retryLabel: isIncompleteLast ? "Retry response" : "Regenerate",
        stats: savedStats,
        incompleteNote: isIncompleteLast ? (incompleteInfo?.label || "Response was interrupted before finishing.") : ""
      });
    }
  });

  if (list.length && list[list.length - 1].role !== "assistant") {
    const retryWrap = document.createElement("div");
    retryWrap.className = "msg-actions";
    retryWrap.append(makeActionBtn("Retry response", "Retry response generation", () => runGeneration(null, true), "action-btn retry retry-emphasis"));
    messages.append(retryWrap);
  }

  if (preserveScroll) transcript.scrollTop = prevTop;
  else {
    follow = true;
    scrollEnd();
  }
  updateControls();
}

function saveCurrentDraft() {
  const key = state.selected || "__new__";
  if (input.value) state.drafts.set(key, input.value);
  else state.drafts.delete(key);
}

function restoreDraft(chatId) {
  const key = chatId || "__new__";
  input.value = state.drafts.get(key) || "";
  resizeInput();
}

async function selectChat(id) {
  if (state.busy) return;
  saveCurrentDraft();
  const loadId = ++state.loadId;
  try {
    const chat = await api("/api/chats/" + id);
    if (loadId !== state.loadId) return;
    state.selected = id;
    state.fork = null;
    clearAttachment();
    restoreDraft(id);
    renderHistory();
    showChat(chat);
    status("");
    if (window.matchMedia("(max-width: 900px)").matches) setSidebar(false);
  } catch (error) {
    status(error.message, true);
  }
}

function newChat(force = false) {
  if (state.busy && !force) return;
  saveCurrentDraft();
  clearAllThinkingTimers();
  state.loadId++;
  state.selected = null;
  state.fork = null;
  clearAttachment();
  messages.replaceChildren();
  $("jump").hidden = true;
  follow = true;
  $("welcome").hidden = false;
  input.value = "";
  resizeInput();
  status("");
  restoreDraft(null);
  renderHistory();
  status("");
  updateControls();
  if (window.matchMedia("(max-width: 900px)").matches) setSidebar(false);
  input.focus();
}

function closeDeleteChatDialog(wasDeleted = false) {
  const dialog = $("delete-chat-dialog");
  if (!dialog) return;
  const chatId = deleteDialogState.chat?.id || null;
  const trigger = deleteDialogState.trigger;
  if (dialog.open) dialog.close();
  document.body.classList.remove("dialog-open");
  deleteDialogState.deleting = false;
  deleteDialogState.chat = null;
  deleteDialogState.previewSeq++;
  deleteDialogState.trigger = null;
  if (!wasDeleted) {
    let target = (trigger && trigger.isConnected) ? trigger : null;
    if (!target && chatId) {
      target = document.querySelector('.chat-item[data-chat-id="' + chatId + '"] .chat-more');
    }
    if (!target || !target.isConnected) target = $("header-delete-chat");
    if (target && !target.hidden && typeof target.focus === "function") {
      target.focus();
    }
  }
}

async function openDeleteChatDialog(chat, triggerEl = null) {
  const dialog = $("delete-chat-dialog");
  if (!dialog || !chat?.id || deleteDialogState.deleting) return;
  closeFloatingMenus();
  const previewSeq = ++deleteDialogState.previewSeq;
  deleteDialogState.chat = chat;
  deleteDialogState.trigger = triggerEl || document.activeElement;
  deleteDialogState.deleting = false;

  const titleText = displayChatTitle(chat.title);
  $("delete-chat-title").textContent = "Delete chat?";
  $("delete-chat-desc").textContent = titleText && titleText !== "New chat"
    ? "This action can't be undone. \"" + titleText + "\" and its messages will be permanently deleted from your accessible chat history."
    : "This action can't be undone. The conversation and its messages will be permanently deleted from your accessible chat history.";

  const filesRow = $("delete-chat-files-row");
  const filesCheck = $("delete-chat-files");
  const filesLabel = $("delete-chat-files-label");
  const sharedNote = $("delete-chat-shared-note");
  const activeNote = $("delete-chat-active-note");
  const errBox = $("delete-chat-error");
  const confirmBtn = $("delete-chat-confirm");
  const cancelBtn = $("delete-chat-cancel");
  const closeBtn = $("delete-chat-close");

  filesCheck.checked = false;
  filesCheck.disabled = false;
  filesRow.hidden = true;
  sharedNote.hidden = true;
  sharedNote.textContent = "";
  activeNote.hidden = !(state.busy && state.selected === chat.id);
  activeNote.textContent = state.busy && state.selected === chat.id
    ? "An active response in this chat will be stopped."
    : "";
  errBox.hidden = true;
  errBox.textContent = "";
  confirmBtn.disabled = false;
  confirmBtn.textContent = "Delete chat";
  cancelBtn.disabled = false;
  closeBtn.disabled = false;

  document.body.classList.add("dialog-open");
  dialog.showModal();
  cancelBtn.focus();

  try {
    const preview = await api("/api/chats/" + chat.id + "/delete-preview");
    if (previewSeq !== deleteDialogState.previewSeq || !dialog.open) return;

    const unsharedCount = Number(preview.unshared_count || 0);
    const sharedCount = Number(preview.shared_count || 0);
    if (preview.exists === false) {
      activeNote.textContent = "This conversation is no longer present. Confirming will refresh your list.";
      activeNote.hidden = false;
    } else if (preview.active_job_id || (state.busy && state.selected === chat.id)) {
      activeNote.textContent = "An active response in this chat will be stopped before deletion.";
      activeNote.hidden = false;
    }

    if (unsharedCount > 0) {
      filesLabel.textContent = "Also delete " + unsharedCount + " file" + (unsharedCount === 1 ? "" : "s") + " uploaded or created in this chat";
      filesRow.hidden = false;
    } else {
      filesRow.hidden = true;
      filesCheck.checked = false;
    }

    if (sharedCount > 0) {
      sharedNote.textContent = sharedCount + " shared file" + (sharedCount === 1 ? "" : "s") + " referenced by another chat or project will be kept in your library.";
      sharedNote.hidden = false;
    }
  } catch {
    // Preview is optional in local SQLite mode; keep safe default (no unshared files shown).
  }
}

async function executeDeleteChatConfirm() {
  const dialog = $("delete-chat-dialog");
  const chat = deleteDialogState.chat;
  if (!dialog || !chat?.id || deleteDialogState.deleting) return;

  const confirmBtn = $("delete-chat-confirm");
  const cancelBtn = $("delete-chat-cancel");
  const closeBtn = $("delete-chat-close");
  const filesCheck = $("delete-chat-files");
  const errBox = $("delete-chat-error");
  const deleteFiles = !$("delete-chat-files-row").hidden && filesCheck.checked;

  deleteDialogState.deleting = true;
  confirmBtn.disabled = true;
  confirmBtn.textContent = "Deleting chat...";
  cancelBtn.disabled = true;
  closeBtn.disabled = true;
  filesCheck.disabled = true;
  errBox.hidden = true;
  errBox.textContent = "";

  try {
    if (state.busy && state.selected === chat.id) {
      state.cancelReason = "deleted";
      state.controller?.abort();
      await new Promise(resolve => setTimeout(resolve, 100));
    }

    const result = await api("/api/chats/" + chat.id, {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ delete_files: deleteFiles })
    });

    state.deletedChatIds.add(chat.id);
    state.drafts.delete(chat.id);
    if (pinned.has(chat.id)) {
      pinned.delete(chat.id);
      if (!window.workspaceFetch) {
        try { localStorage.setItem("ai-app-pins", JSON.stringify([...pinned])); } catch {}
      }
    }
    for (const key of [...state.statsMap.keys()]) {
      if (key.startsWith(chat.id + ":")) state.statsMap.delete(key);
    }

    const wasSelected = state.selected === chat.id;
    closeDeleteChatDialog(true);
    state.chats = state.chats.filter(c => c.id !== chat.id);
    if (wasSelected) newChat(true);
    else renderHistory();
    await refresh().catch(() => {});

    const deletedFiles = Number(result?.deleted_files_count || 0);
    const sharedKept = Number(result?.preserved_shared_count || 0);
    const preservedLib = Number(result?.preserved_artifacts_count || 0) + Number(result?.preserved_attachments_count || 0);
    let notice = "Chat deleted";
    if (result?.already_deleted) {
      notice = "Chat already deleted";
    } else if (deleteFiles && deletedFiles > 0 && sharedKept > 0) {
      notice = "Chat deleted · Deleted " + deletedFiles + " file" + (deletedFiles === 1 ? "" : "s") + "; " + sharedKept + " shared kept";
    } else if (deleteFiles && deletedFiles > 0) {
      notice = "Chat deleted · Also deleted " + deletedFiles + " file" + (deletedFiles === 1 ? "" : "s");
    } else if (!deleteFiles && preservedLib > 0) {
      notice = "Chat deleted · Associated files kept in your library";
    }
    showToast(notice);
  } catch (error) {
    deleteDialogState.deleting = false;
    confirmBtn.disabled = false;
    confirmBtn.textContent = "Delete chat";
    cancelBtn.disabled = false;
    closeBtn.disabled = false;
    filesCheck.disabled = false;

    let msg = "Couldn't delete this chat. Please try again.";
    if (error?.httpStatus === 401 || /session expired|sign in/i.test(error?.message || "")) {
      msg = "Your session expired. Sign in again and retry.";
    } else if (error?.code === "storage_delete_failed" && error?.message) {
      msg = error.message;
    } else if (/offline|network|failed to fetch/i.test(error?.message || "")) {
      msg = "Network interruption while deleting chat. Please try again.";
    } else if (error?.message && !/request failed \(400\)/i.test(error.message)) {
      msg = "Couldn't delete this chat. Please try again. (" + error.message + ")";
    }
    errBox.textContent = msg;
    errBox.hidden = false;
    confirmBtn.focus();
  }
}

function updateControls() {
  const hasModel = Boolean($("model").value);
  const tunnelBlocked = window.workspaceFetch && (
    !state.online ||
    !state.chatModels.length ||
    state.modelLoading ||
    ["tunnel_offline", "auth_failed", "misconfigured"].includes(state.tunnelStatus)
  );
  const unavailable = state.busy || !state.online || !hasModel || Boolean(tunnelBlocked);
  const emptyPrompt = !input.value.trim() && !attachment;

  $("send").disabled = unavailable || emptyPrompt || attachmentReading;
  $("attach").disabled = state.busy;
  $("remove-file").disabled = state.busy;
  $("model").disabled = state.busy || !state.online || !state.chatModels.length || Boolean(tunnelBlocked);
  $("refresh-models").disabled = state.busy || state.modelLoading || !state.online;
  $("new-chat").disabled = state.busy;
  $("stop").hidden = !state.busy;
  $("send").hidden = state.busy;
  const effortButton = $("thinking-effort-button");
  if (effortButton) effortButton.disabled = state.busy;
  if (state.busy) setThinkingEffortOpen(false);
  document.querySelectorAll("[data-prompt], .message.user .action-btn").forEach(el => {
    el.disabled = state.busy;
  });
  document.querySelectorAll(".retry").forEach(el => {
    el.disabled = unavailable;
  });
}

function setBusy(value) {
  state.busy = value;
  if (!value) state.generationPhase = "";
  syncIndicators();
  updateControls();
}

function computeUnifiedStatus() {
  if (state.busy) {
    const phase = state.generationPhase || "thinking";
    if (phase === "loading") return { label: "Loading model...", cls: "is-loading" };
    if (phase === "generating") return { label: "Generating...", cls: "is-generating" };
    if (phase === "reconnecting") return { label: "Reconnecting...", cls: "is-warning" };
    if (phase === "connecting") return { label: "Connecting...", cls: "is-loading" };
    return { label: "Thinking...", cls: "is-thinking" };
  }
  if (!state.online) {
    if (state.tunnelStatus === "auth_failed") return { label: "Authentication failed", cls: "is-error" };
    return { label: "Ollama offline", cls: "is-offline" };
  }
  if (state.tunnelStatus === "busy") return { label: "Model busy", cls: "is-busy" };
  if (state.tunnelStatus === "tunnel_offline") return { label: "Ollama offline", cls: "is-offline" };
  if (state.tunnelStatus === "auth_failed") return { label: "Authentication failed", cls: "is-error" };
  if (state.tunnelStatus === "misconfigured") return { label: "Configuration error", cls: "is-error" };
  if (state.tunnelStatus === "timeout" || state.tunnelStatus === "stream_interrupted") return { label: "Response interrupted", cls: "is-warning" };
  if (state.modelLoading) return { label: "Loading model...", cls: "is-loading" };
  if (state.lastOutcome === "interrupted") return { label: "Response interrupted", cls: "is-warning" };
  if (!state.chatModels.length && window.workspaceFetch) return { label: "Ollama offline", cls: "is-offline" };
  return { label: "Ready", cls: "is-ready" };
}

function syncIndicators() {
  const { label, cls } = computeUnifiedStatus();
  const indicator = $("connection");
  const connLabel = $("connection-label");
  const providerBtn = $("provider");
  const providerLabel = $("provider-label");

  indicator.className = "connection " + cls;
  if (connLabel) connLabel.textContent = label;
  if (providerBtn) providerBtn.className = "provider " + cls;
  if (providerLabel) providerLabel.textContent = label;

  const backendText = state.execution === "direct"
    ? "Direct · Ollama"
    : state.execution === "node" ? "Node · Ollama"
    : state.execution === "worker"
      ? "Worker · Ollama"
      : "Local · " + (state.config?.provider || "Ollama");

  if ($("conn-detail-status")) $("conn-detail-status").textContent = label;
  if ($("conn-detail-backend")) $("conn-detail-backend").textContent = backendText;
  if ($("conn-detail-model")) $("conn-detail-model").textContent = $("model").value ? formatModelName($("model").value) : "Unavailable";
  if ($("conn-detail-embed")) {
    $("conn-detail-embed").textContent = state.embeddingModels.length
      ? "Ready (" + state.embeddingModels.map(formatModelName).join(", ") + ")"
      : "Not detected";
  }
}

function setOnline(online) {
  state.online = online;
  const indicator = $("connection");
  const label = online ? (window.workspaceFetch ? "Cloud connected" : "Backend online") : "Backend offline";
  if (indicator.textContent !== label) indicator.textContent = label;
  indicator.className = "connection " + (online ? "online" : "offline");
  syncIndicators();
  updateControls();
}

function inferTunnelCode(error) {
  if (error?.code) return error.code;
  const msg = String(error?.message || "");
  if (/auth|401|403/i.test(msg)) return "auth_failed";
  if (/timed out|timeout|504/i.test(msg)) return "timeout";
  if (/busy|concurrent|rate limit/i.test(msg)) return "busy";
  if (/offline|unreachable|502|503|tunnel|connect/i.test(msg)) return "tunnel_offline";
  return "";
}

async function loadModels() {
  if (state.busy) return;
  const selector = $("model");
  const previous = selector.value;
  if (previous) state.lastSelectedModel = previous;
  state.modelLoading = true;
  syncIndicators();
  updateControls();

  try {
    let saved = "";
    try { saved = localStorage.getItem("ai-app-model") || ""; } catch {}
    const data = await api("/api/models");
    if (state.busy) return;

    state.models = data.models || [];
    state.chatModels = data.chat_models || state.models;
    state.embeddingModels = data.embedding_models || [];
    state.loadedModels = data.loaded_models || [];
    state.tunnelStatus = data.tunnel_status || (state.chatModels.length ? "online" : "");
    state.execution = data.execution || "";

    selector.replaceChildren();
    if (!state.chatModels.length) {
      const emptyLabels = {
        tunnel_offline: "Ollama offline",
        auth_failed: "Auth failed",
        misconfigured: "Config error",
        timeout: "Timed out"
      };
      const option = document.createElement("option");
      option.value = "";
      option.textContent = emptyLabels[state.tunnelStatus] || "No installed models";
      selector.append(option);
      const err = new Error(data.message || "No chat models available from Ollama.");
      err.code = state.tunnelStatus || "tunnel_offline";
      throw err;
    }

    for (const name of state.chatModels) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = formatModelName(name);
      selector.append(option);
    }

    const choice = state.chatModels.find(m => /^tfm-8b(?::latest)?$/i.test(m));
    // Keep the existing selector as an internal compatibility control.
    // Do not silently substitute a vision or embedding model for text chat.
    selector.value = choice || "";
    state.lastSelectedModel = selector.value;
    state.online = true;
  } catch (error) {
    if (!state.busy) {
      state.chatModels = [];
      state.loadedModels = [];
      state.tunnelStatus = inferTunnelCode(error);
      selector.replaceChildren();
      const option = document.createElement("option");
      option.value = "";
      option.textContent = state.tunnelStatus === "auth_failed"
        ? "Auth failed"
        : state.tunnelStatus === "tunnel_offline"
          ? "Ollama offline"
          : "Models unavailable";
      selector.append(option);
    }
    throw error;
  } finally {
    state.modelLoading = false;
    syncIndicators();
    updateControls();
  }
}

function scheduleNextCheck() {
  clearTimeout(state.reconnectTimer);
  const healthy = state.online && (!window.workspaceFetch || (state.tunnelStatus === "online" && state.chatModels.length > 0));
  let delay;
  if (healthy) {
    state.reconnectAttempt = 0;
    delay = 30000;
  } else {
    const backoff = [5000, 10000, 20000, 30000];
    delay = backoff[Math.min(state.reconnectAttempt, backoff.length - 1)];
    state.reconnectAttempt += 1;
  }
  state.reconnectTimer = setTimeout(() => {
    if (state.busy) {
      scheduleNextCheck();
      return;
    }
    checkConnection();
  }, delay);
}

async function checkConnection() {
  if (state.busy) {
    scheduleNextCheck();
    return;
  }
  clearTimeout(state.reconnectTimer);
  state.healthController?.abort();
  const controller = new AbortController();
  state.healthController = controller;
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, 5000);
  try {
    const wasOnline = state.online;
    const wasTunnelHealthy = state.tunnelStatus === "online" && state.chatModels.length > 0;
    const nextConfig = await api("/api/config", { signal: controller.signal });
    if (state.busy || controller.signal.aborted) return;
    state.config = nextConfig;
    setOnline(true);
    if (!wasOnline || !state.chatModels.length || state.tunnelStatus !== "online") {
      try {
        await loadModels();
        if (!state.busy && !controller.signal.aborted && (!wasOnline || !wasTunnelHealthy) && state.chatModels.length) {
          if (state.lastOutcome === "interrupted") {
            status("Connected · Previous response interrupted — click Continue response or Retry response.", "warning");
          } else if ($("status").classList.contains("error")) {
            status("Connected · models restored.");
          }
        }
      } catch (error) {
        if (!state.busy && !controller.signal.aborted && state.lastOutcome !== "interrupted") status(error.message, true);
      }
    }
    try {
      await refresh();
      if (state.selected && !state.busy && !controller.signal.aborted && (!messages.children.length || state.lastOutcome === "interrupted")) {
        const latestChat = await api("/api/chats/" + state.selected);
        if (!state.busy && !controller.signal.aborted) {
          const lastSaved = latestChat.messages?.[latestChat.messages.length - 1];
          const incompleteInfo = lastSaved?.role === "assistant" ? describeIncompleteStats(lastSaved.stats || lastSaved.metadata) : null;
          const stillInterrupted = lastSaved?.role !== "assistant" || Boolean(incompleteInfo?.isIncomplete);
          showChat(latestChat, true, stillInterrupted);
          if (!stillInterrupted && state.lastOutcome === "interrupted") {
            state.lastOutcome = "";
            state.interruptedReason = "";
            status("Recovered completed response from server.");
          }
        }
      }
    } catch (error) {
      if (!state.busy && !controller.signal.aborted) status("History unavailable: " + error.message, true);
    }
  } catch {
    if (!state.busy && (!controller.signal.aborted || timedOut)) {
      state.tunnelStatus = "";
      setOnline(false);
    }
  } finally {
    clearTimeout(timer);
    if (state.healthController === controller) state.healthController = null;
    scheduleNextCheck();
  }
}

async function readStream(response, onDelta, onStatus, onStats, onReset, onToolStatus, onArtifact, onJob) {
  if (!response.body) throw new Error("Streaming response is empty.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = false;

  const handle = line => {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "delta") onDelta(event.text);
    else if (event.type === "job" || event.type === "meta") onJob?.(event);
    else if (event.type === "reset") onReset?.();
    else if (event.type === "status") onStatus(event.text, event.phase, event);
    else if (event.type === "tool_status") onToolStatus?.(event);
    else if (event.type === "artifact") onArtifact?.(event.artifact);
    else if (event.type === "stats") onStats(event.stats);
    else if (event.type === "done") done = true;
    else if (event.type === "error") {
      const err = new Error(event.error || event.message || "Generation failed");
      if (event.code) err.code = event.code;
      err.partialSaved = Boolean(event.partial_saved);
      err.truncated = Boolean(event.truncated);
      if (event.done_reason) err.doneReason = String(event.done_reason);
      if (event.stats && typeof event.stats === "object") err.stats = event.stats;
      throw err;
    }
  };

  while (!done) {
    const { value, done: ended } = await reader.read();
    if (ended) break;
    buffer += decoder.decode(value, { stream: true });
    let index;
    while ((index = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + 1);
      handle(line);
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) handle(buffer);
  return done;
}

async function submit(event) {
  event.preventDefault();
  if (state.busy) return;
  let message = input.value.trim();
  if (!message && !attachment) return;
  if (attachmentReading) return;
  const attachedMeta = attachment ? { ...attachment } : null;
  if (attachment?.kind === "image") {
    if (!window.workspaceFetch || state.execution === "worker") {
      status("Image chat requires the direct Supabase/Ollama backend.", true);
      return;
    }
    if (!state.chatModels.some(m => m === "qwen3-vl:4b-instruct") ||
        !state.chatModels.some(m => m === "qwen3-vl:8b-thinking")) {
      status("Both TFM vision engines must be installed and available. Refresh models.", true);
      return;
    }
    message = message || "Describe the image and extract any visible text.";
    if (message.length > 2000) {
      status("Shorten the image question to 2,000 characters or fewer.", true);
      return;
    }
  } else if (attachment) {
    message = [message, "File: " + attachment.name + "\n" + attachment.text].filter(Boolean).join("\n\n");
  }
  if (message.length > 12000) {
    status("Message and attachment exceed 12,000 characters.", true);
    return;
  }
  await runGeneration(message, false, attachedMeta);
}

async function ensureSlotReadyBeforeRetry(maxWaitMs = 6000) {
  if (!window.workspaceFetch) return true;
  const deadline = Date.now() + maxWaitMs;
  while (Date.now() < deadline) {
    try {
      const slot = await api("/api/slot-status");
      if (!slot || !slot.busy || slot.state === "idle") return true;
      status(slot.state === "cancelling" ? "Releasing previous inference slot..." : "Waiting for active inference to finish...");
    } catch {
      return true;
    }
    await new Promise(r => setTimeout(r, 450));
  }
  return false;
}

async function runGeneration(message, modeOrRetry, uploadedFile = null) {
  const reqKind = modeOrRetry === "continue" ? "continue" : modeOrRetry ? "retry" : "chat";
  const retry = reqKind !== "chat";
  if (state.busy || !state.online || !state.chatModels.length || state.modelLoading || (retry && !state.selected)) return;

  // Snapshot effort for the entire generation/retry flow. Auto leaves existing routing unchanged.
  const generationEffort = THINKING_EFFORTS[state.thinkingEffort].value;
  // Stop any background health check without touching generation controller so polling never races active inference.
  clearTimeout(state.reconnectTimer);
  state.healthController?.abort();

  let controller = new AbortController();
  let signal = controller.signal;
  state.controller = controller;
  state.lastOutcome = "";
  state.generationPhase = "connecting";
  setBusy(true);
  const start = performance.now();
  let phase = "Preparing response", stats = {}, failure = "", sent = false, attempted = false;
  const tick = () => status(phase + " · " + Math.floor((performance.now() - start) / 1000) + "s", false, phase);
  tick();
  const timer = setInterval(tick, 1000);
  state.controller = new AbortController();
  const signal = state.controller.signal;

  let pending = "";
  let continueBaseText = "";
  let continueNewText = "";
  let stats = {};
  let failure = "";
  let failureCode = "";
  let sent = false;
  let attempted = false;
  let receivingDeltas = false;
  let streamCompleted = false;
  let rafId = 0;

  let activeJobId = null;
  let currentMode = "standard";
  let currentThink = false;
  let currentSkippable = false;
  let skippedThinking = false;
  let skipRequested = false;
  let skipController = null;
  let stopRequestedByUser = false;

  status(reqKind === "continue" ? "Continuing response..." : "Preparing response...");
  let userEntry = null;
  let answer = null;
  let liveArtifactCard = null;
  let lastToolData = null;
  const streamedArtifacts = [];

  const handleSkipRequest = () => {
    if (skipRequested || skippedAttemptUsedFlag || receivingDeltas || !currentSkippable || !state.busy) return;
    skipRequested = true;
    skipController = controller;
    if (answer?.thinking) {
      answer.thinking.update({
        skipping: true,
        skippable: false,
        label: "Preparing concise response...",
        activity: "Skipping extended thinking"
      });
    }
    status("Switching to concise response…");
    controller.abort();
  };
  let skippedAttemptUsedFlag = false;

  // Override stop handler hook cleanly so user Stop sets stopRequestedByUser (vs Skip abort).
  state.cancelCurrentGeneration = () => {
    stopRequestedByUser = true;
    controller.abort();
  };

  try {
    if (!state.selected) {
      state.selected = (await api("/api/chats", json("POST", state.fork ? { fork: state.fork } : {}))).id;
      state.fork = null;
      await refresh();
    }
    if (reqKind === "retry" || reqKind === "continue") {
      await ensureSlotReadyBeforeRetry(6500);
    }
    if (!retry) {
      userEntry = addMessage("user", uploadedFile?.kind === "image" ? message + "\n\n[Image attached: " + uploadedFile.name + "]" : message);
      state.drafts.delete(state.selected);
      state.drafts.delete("__new__");
      input.value = "";
      resizeInput();
      clearAttachment();
    } else if (reqKind === "continue") {
      const existingAssistantNodes = [...messages.querySelectorAll(".msg.assistant")];
      const lastAssistantNode = existingAssistantNodes[existingAssistantNodes.length - 1];
      if (lastAssistantNode) {
        const lastSavedChat = await api("/api/chats/" + state.selected).catch(() => null);
        const lastSavedMsg = lastSavedChat?.messages?.[lastSavedChat.messages.length - 1];
        continueBaseText = lastSavedMsg?.role === "assistant"
          ? String(lastSavedMsg.content || "")
          : "";
        if (lastSavedMsg?.stats || lastSavedMsg?.metadata) {
          stats = { ...(lastSavedMsg.stats || lastSavedMsg.metadata) };
        }
        lastAssistantNode.remove();
        if (messages.lastElementChild?.classList.contains("msg-incomplete-note")) {
          messages.lastElementChild.remove();
        }
      }
      pending = continueBaseText;
    } else if (messages.lastElementChild?.classList.contains("msg-actions")) {
      messages.lastElementChild.remove();
    }

    answer = addMessage("assistant", pending, {
      render: Boolean(pending),
      thinking: true,
      onSkip: handleSkipRequest
    });
    state.generationPhase = reqKind === "continue" ? "generating" : "thinking";
    syncIndicators();

    const scheduleRender = () => {
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        if (!answer) return;
        if (window.renderMarkdownIncremental) {
          window.renderMarkdownIncremental(answer.text, pending, txt => copyText(txt));
        } else {
          answer.text.textContent = pending;
        }
        if (follow) scrollEnd();
      });
    };

    const runStreamAttempt = async (reqType, useSkipThinking) => {
      const idempotencyKey = typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : undefined;
      const payload = { chat_id: state.selected, model: $("model").value };
      if (idempotencyKey) payload.idempotency_key = idempotencyKey;
      if (window.workspaceFetch && reqType !== "continue" && !useSkipThinking &&
          generationEffort !== "auto" && uploadedFile?.kind !== "image") {
        payload.thinking_effort = generationEffort;
      }
      if (reqType === "chat") {
        payload.message = message;
        if (uploadedFile && window.workspaceFetch) payload.uploaded_file = uploadedFile;
      }
      if (useSkipThinking) payload.skip_thinking = true;
      attempted = true;

      const endpoint = reqType === "continue" ? "/api/continue" : reqType === "retry" ? "/api/retry" : "/api/chat";
      const response = await (window.workspaceFetch || fetch)(endpoint, json("POST", payload, signal));
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        const err = new Error(data.error || ("Request failed (" + response.status + ")"));
        err.code = data.code || "";
        throw err;
      }

      sent = true;
      if (window.workspaceFetch && state.tunnelStatus === "model_loading") {
        state.tunnelStatus = "online";
        syncIndicators();
      }

      return await readStream(
        response,
        delta => {
          if (!receivingDeltas) {
            receivingDeltas = true;
            state.generationPhase = "generating";
            answer.thinking?.update({
              phase: "generating",
              label: skippedThinking ? "Generating concise response..." : (reqType === "continue" ? "Continuing response..." : "Generating response..."),
              skippable: false,
              skipping: false,
              compact: (currentMode === "fast" && !skippedThinking) || reqType === "continue"
            });
            syncIndicators();
            status(reqType === "continue" ? "Continuing response…" : "Generating response…");
          }
          if (reqType === "continue" && continueBaseText) {
            continueNewText += delta;
            pending = mergeContinuationText(continueBaseText, continueNewText);
          } else {
            pending += delta;
          }
          scheduleRender();
        },
        (text, phase, ev) => {
          const lower = String(text || "").toLowerCase();
          const act = ev?.activity;
          const acts = Array.isArray(ev?.activities) ? ev.activities : undefined;
          if (phase === "loading" || /loading model|warming/i.test(lower)) {
            state.generationPhase = "loading";
            answer.thinking?.update({
              phase: "loading",
              label: "Loading model...",
              activity: act,
              activities: acts,
              skippable: currentSkippable,
              compact: false
            });
            if (window.workspaceFetch && !receivingDeltas) state.tunnelStatus = "model_loading";
          } else if (phase === "reconnecting" || /reconnect/i.test(lower)) {
            state.generationPhase = "reconnecting";
            answer.thinking?.update({
              phase: "reconnecting",
              label: "Reconnecting...",
              activity: act,
              activities: acts
            });
          } else if (/preparing content/i.test(lower)) {
            state.generationPhase = "generating";
            answer.thinking?.update({
              phase: "generating",
              label: "Preparing content...",
              skippable: false,
              activity: act,
              activities: acts
            });
          } else if (/generating file|saving file/i.test(lower)) {
            state.generationPhase = "generating";
            answer.thinking?.update({
              phase: "generating",
              label: text,
              skippable: false,
              activity: act,
              activities: acts
            });
          } else if (phase === "preparing") {
            state.generationPhase = "connecting";
            answer.thinking?.update({
              phase: "preparing",
              label: text || "Preparing response...",
              activity: act,
              activities: acts,
              skippable: currentSkippable,
              compact: currentMode === "fast" && !skippedThinking
            });
          } else if (phase === "generating" || receivingDeltas) {
            state.generationPhase = "generating";
            answer.thinking?.update({
              phase: "generating",
              label: skippedThinking ? "Generating concise response..." : "Generating response...",
              skippable: false,
              thinkingMs: ev?.thinking_ms,
              activity: act,
              activities: acts
            });
          } else {
            state.generationPhase = "thinking";
            answer.thinking?.update({
              phase: "thinking",
              label: "Thinking...",
              thinkEnabled: currentThink,
              skippable: currentSkippable,
              activity: act,
              activities: acts,
              compact: false
            });
          }
          syncIndicators();
          status(text || "Working…");
        },
        value => {
          stats = value || {};
        },
        () => {
          pending = "";
          answer.text.replaceChildren();
        },
        toolEv => {
          if (!answer) return;
          lastToolData = {
            state: toolEv.state || "preparing",
            status: toolEv.state || "preparing",
            format: toolEv.format || "pdf",
            filename: toolEv.filename || "document.pdf",
            size_bytes: toolEv.size_bytes,
            page_count: toolEv.page_count,
            error: toolEv.error
          };
          if (!liveArtifactCard) liveArtifactCard = answer.addArtifactCard(lastToolData);
          else liveArtifactCard.update(lastToolData);
        },
        artifact => {
          if (!artifact) return;
          streamedArtifacts.push(artifact);
          if (!answer) return;
          if (!liveArtifactCard) liveArtifactCard = answer.addArtifactCard(artifact);
          else liveArtifactCard.update(artifact);
        },
        jobEv => {
          if (!jobEv) return;
          if (jobEv.job_id || jobEv.job) activeJobId = jobEv.job_id || jobEv.job;
          if (jobEv.mode) currentMode = jobEv.mode;
          if (typeof jobEv.think === "boolean") currentThink = jobEv.think;
          if (typeof jobEv.skippable === "boolean") currentSkippable = jobEv.skippable;
          if (jobEv.skipped_thinking) skippedThinking = true;
          answer.thinking?.update({
            thinkEnabled: currentThink,
            skippable: currentSkippable && !receivingDeltas && !skippedAttemptUsedFlag,
            compact: !currentThink && !skippedThinking
          });
        }
      );
    };

    const generationChatId = state.selected;
    state.cancelReason = "";
    let attemptError = null;
    try {
      streamCompleted = await runStreamAttempt(reqKind, false);
    } catch (err) {
      attemptError = err;
    }

    if (skipRequested && !stopRequestedByUser && !skippedAttemptUsedFlag && !state.deletedChatIds.has(generationChatId)) {
      // Safe Skip flow: confirm upstream job cancellation & slot release, then start concise fast retry.
      skippedAttemptUsedFlag = true;
      skippedThinking = true;
      pending = continueBaseText || "";
      continueNewText = "";
      receivingDeltas = false;
      currentSkippable = false;
      if (activeJobId || generationChatId) {
        await api("/api/cancel", json("POST", {
          job: activeJobId,
          conversation_id: generationChatId
        })).catch(() => {});
      }
      await ensureSlotReadyBeforeRetry(6500);
      if (stopRequestedByUser || state.deletedChatIds.has(generationChatId)) {
        throw new Error("Stopped generating.");
      }
      controller = new AbortController();
      signal = controller.signal;
      state.controller = controller;
      answer.thinking?.update({
        phase: "preparing",
        label: "Preparing concise response...",
        skippable: false,
        skipping: false,
        compact: false
      });
      streamCompleted = await runStreamAttempt(reqKind === "continue" ? "continue" : "retry", true);
    } else if (attemptError) {
      throw attemptError;
    }

    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (window.renderMarkdown && answer) {
      window.renderMarkdown(answer.text, pending, txt => copyText(txt));
    }
    if (!streamCompleted) {
      if (signal.aborted && (stopRequestedByUser || state.cancelReason === "deleted")) {
        failureCode = "cancelled";
        failure = "Response cancelled.";
        answer.thinking?.fail("Response cancelled.", "cancelled");
      } else {
        failureCode = "stream_interrupted";
        failure = pending
          ? "Response interrupted mid-stream. Partial answer preserved."
          : "Stream ended before completion. Click Retry to run again.";
        answer.thinking?.fail("Connection interrupted.", "stream_interrupted");
      }
    } else {
      state.tunnelStatus = "online";
      answer.thinking?.complete({
        thinkingMs: stats?.thinking_ms,
        skippedThinking: Boolean(skippedThinking || stats?.skipped_thinking),
        think: currentThink || stats?.think === true,
        finalActivities: stats?.activities
      });
    }
  } catch (error) {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (liveArtifactCard && !streamedArtifacts.length) {
      liveArtifactCard.update({
        state: "failed",
        status: "failed",
        error: error.message || "Generation failed."
      });
    }
    const abortedByUser = stopRequestedByUser || (signal.aborted && !skipRequested);
    failureCode = abortedByUser ? "cancelled" : (error.code || "");
    if (error.stats && typeof error.stats === "object") {
      stats = { ...stats, ...error.stats };
    }
    failure = abortedByUser
      ? "Response cancelled."
      : failureCode === "token_budget_exhausted"
        ? "Response reached the generation token limit. Click Continue response to finish."
        : (error.message || "Response failed.");
    if (answer?.thinking) {
      const panelFailLabel = abortedByUser
        ? "Response cancelled."
        : failureCode === "token_budget_exhausted"
          ? "Token limit reached · partial answer saved."
          : failureCode === "timeout"
            ? "Generation timed out."
            : (failureCode === "auth_failed" || failureCode === "model_not_found")
              ? "Model unavailable."
              : "Connection interrupted.";
      answer.thinking.fail(panelFailLabel, failureCode);
    }
    if (!attempted && !retry) {
      input.value = message;
      resizeInput();
    }
  } finally {
    const deletedDuringRun = state.cancelReason === "deleted";
    const keepExpandedAfterRender = answer?.thinking?.isExpanded?.() || false;
    const clientThinkingMs = answer?.thinking?.getMeasuredThinkingMs?.() || 0;
    state.cancelReason = "";
    state.cancelCurrentGeneration = null;
    answer?.thinking?.destroy();
    let historyWarning = "";

    if (state.selected && !state.deletedChatIds.has(state.selected) && sent) {
      try {
        const saved = await api("/api/chats/" + state.selected);
        if (pending && (!saved.messages?.length || saved.messages[saved.messages.length - 1].role !== "assistant")) {
          if (stats && Object.keys(stats).length) {
            stats = { ...stats, model: stats.model || $("model").value };
          }
          showChat(saved, false, Boolean(failure), { expandLastThinking: keepExpandedAfterRender });
          const partial = addMessage("assistant", pending, { render: true, thinkingStats: stats, thinkingExpanded: keepExpandedAfterRender });
          attachAssistantToolbar(partial, pending, {
            canRetry: true,
            canContinue: Boolean(pending.trim()),
            retryLabel: "Retry response",
            stats,
            incompleteNote: describeIncompleteStats({ ...(stats || {}), interrupted: true, termination_reason: failureCode || stats?.termination_reason })?.label || "Response was interrupted before finishing."
          });
        } else {
          if (saved.messages?.length && saved.messages[saved.messages.length - 1].role === "assistant") {
            const lastMsg = saved.messages[saved.messages.length - 1];
            if (streamedArtifacts.length && (!lastMsg.artifacts || !lastMsg.artifacts.length)) {
              lastMsg.artifacts = streamedArtifacts;
            }
            const mergedStats = {
              ...(lastMsg.stats || {}),
              ...stats,
              model: stats.model || lastMsg.stats?.model || $("model").value,
              think: stats.think ?? lastMsg.stats?.think ?? currentThink,
              thinking_ms: stats.thinking_ms || lastMsg.stats?.thinking_ms || (currentThink && clientThinkingMs > 0 ? clientThinkingMs : undefined),
              skipped_thinking: Boolean(skippedThinking || stats.skipped_thinking || lastMsg.stats?.skipped_thinking)
            };
            const key = state.selected + ":" + (lastMsg.id || (saved.messages.length - 1));
            if (buildStatsEntries(mergedStats).length) {
              lastMsg.stats = mergedStats;
              state.statsMap.set(key, mergedStats);
            }
          }
          showChat(saved, false, Boolean(failure), { expandLastThinking: keepExpandedAfterRender });
          if (failure && lastToolData && !streamedArtifacts.length) {
            const failedHolder = addMessage("assistant", failure, { render: false });
            failedHolder.addArtifactCard({
              ...lastToolData,
              state: "failed",
              status: "failed",
              error: failure
            });
          }
        }
      } catch (error) {
        historyWarning = error.message;
      }

      try {
        await refresh();
      } catch (error) {
        if (!historyWarning) historyWarning = error.message;
      }
    } else if (!sent && failure && userEntry) {
      userEntry.article.remove();
      if (!retry) {
        input.value = message;
        if (uploadedFile?.kind === "image") {
          attachment = uploadedFile;
          renderTFMAttachment();
        }
        resizeInput();
      }
      if (!messages.children.length) $("welcome").hidden = false;
    }

    if (deletedDuringRun) {
      state.lastOutcome = "";
      state.interruptedReason = "";
      status("");
    } else if (failure) {
      state.lastOutcome = "interrupted";
      state.interruptedReason = failureCode || "";
      if (!signal.aborted) {
        if (failureCode === "token_budget_exhausted" || failureCode === "stream_interrupted") {
          if (state.chatModels.length) state.tunnelStatus = "online";
        } else {
          const code = failureCode || (/offline|unreachable/i.test(failure) ? "tunnel_offline" : /auth/i.test(failure) ? "auth_failed" : /timeout|timed out/i.test(failure) ? "timeout" : /busy|concurrent|rate limit/i.test(failure) ? "busy" : "");
          if (code) state.tunnelStatus = code;
        }
      } else if (state.tunnelStatus === "busy" && state.chatModels.length) {
        state.tunnelStatus = "online";
      }
      status([failure, historyWarning].filter(Boolean).join(" · "), (signal.aborted || failureCode === "token_budget_exhausted" || failureCode === "stream_interrupted") ? "warning" : true);
    } else if (historyWarning) {
      status(historyWarning, true);
    } else if (!streamCompleted && pending) {
      state.lastOutcome = "interrupted";
      state.interruptedReason = "stream_interrupted";
      status("Response interrupted before completion. Click Continue response or Retry response.", "warning");
    } else {
      state.lastOutcome = "";
      state.interruptedReason = "";
      status("");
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

function setSidebar(open) {
  const wasOpen = $("sidebar").classList.contains("open");
  document.querySelector("main").inert = open;
  if (!open && wasOpen) $("open-sidebar").focus();
  $("sidebar").classList.toggle("open", open);
  $("backdrop").hidden = !open;
  $("open-sidebar").setAttribute("aria-expanded", String(open));
}

function applyTheme(theme) {
  $("appearance").value = theme;
  const effective = theme === "system"
    ? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")
    : theme;
  document.documentElement.dataset.theme = effective;
  const sunIcon = effective === "dark" ? ["M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"] : ["M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"];
  const themeBtn = $("theme");
  themeBtn.replaceChildren();
  if (effective === "dark") {
    const svg = makeSvgIcon(sunIcon, "0 0 24 24", 17);
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", "12");
    circle.setAttribute("cy", "12");
    circle.setAttribute("r", "4");
    svg.prepend(circle);
    themeBtn.append(svg);
  } else {
    themeBtn.append(makeSvgIcon(sunIcon, "0 0 24 24", 17));
  }
  themeBtn.setAttribute("aria-label", effective === "dark" ? "Switch to light mode" : "Switch to dark mode");
  themeBtn.title = effective === "dark" ? "Switch to light mode" : "Switch to dark mode";
  try { localStorage.setItem("ai-app-theme", $("appearance").value); } catch {}
}

function toggleConnectionPopover(triggerEl) {
  const popover = $("connection-popover");
  if (!popover) return;
  const isOpen = !popover.hidden;
  closeFloatingMenus();
  if (!isOpen) {
    popover.hidden = false;
    $("connection")?.setAttribute("aria-expanded", "true");
    $("provider")?.setAttribute("aria-expanded", "true");
  }
  void triggerEl;
}

$("connection")?.addEventListener("click", event => {
  event.stopPropagation();
  toggleConnectionPopover($("connection"));
});

$("provider")?.addEventListener("click", event => {
  event.stopPropagation();
  toggleConnectionPopover($("provider"));
});

document.addEventListener("click", event => {
  const effortControl = $("thinking-effort-control");
  if (effortControl && !effortControl.contains(event.target)) setThinkingEffortOpen(false);
  if (activeMenu && !activeMenu.menu.contains(event.target) && !activeMenu.anchor.contains(event.target)) {
    closeFloatingMenus();
  }
  const connPopover = $("connection-popover");
  if (connPopover && !connPopover.hidden && !connPopover.contains(event.target) && !$("connection")?.contains(event.target) && !$("provider")?.contains(event.target)) {
    closeFloatingMenus();
  }
  if (openStatsAnchor && !openStatsAnchor.contains(event.target)) {
    closeFloatingMenus();
  }
});

$("new-chat").addEventListener("click", newChat);
$("search").addEventListener("input", renderHistory);
initThinkingEffort();
$("composer").addEventListener("submit", submit);
$("stop").addEventListener("click", () => {
  if (state.cancelCurrentGeneration) state.cancelCurrentGeneration();
  else state.controller?.abort();
});

$("header-delete-chat")?.addEventListener("click", () => {
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (activeChat) openDeleteChatDialog(activeChat, $("header-delete-chat"));
});

$("delete-chat-cancel")?.addEventListener("click", () => closeDeleteChatDialog(false));
$("delete-chat-close")?.addEventListener("click", () => closeDeleteChatDialog(false));
$("delete-chat-confirm")?.addEventListener("click", executeDeleteChatConfirm);
$("delete-chat-dialog")?.addEventListener("cancel", event => {
  if (deleteDialogState.deleting) {
    event.preventDefault();
    return;
  }
  event.preventDefault();
  closeDeleteChatDialog(false);
});
$("delete-chat-dialog")?.addEventListener("click", event => {
  if (event.target === $("delete-chat-dialog") && !deleteDialogState.deleting) {
    closeDeleteChatDialog(false);
  }
});
$("delete-chat-dialog")?.addEventListener("keydown", event => trapDialogFocus($("delete-chat-dialog"), event));

$("open-sidebar").addEventListener("click", () => {
  document.querySelector(".shell").classList.remove("collapsed");
  setSidebar(true);
  syncSidebar();
  $("close-sidebar").focus();
  $("shell").classList.remove("collapsed");
  if (matchMedia("(max-width: 900px)").matches) {
    setSidebar(true);
    $("close-sidebar").focus();
  } else {
    $("new-chat").focus();
  }
});

$("close-sidebar").addEventListener("click", () => {
  if (matchMedia("(min-width:721px)").matches) document.querySelector(".shell").classList.add("collapsed");
  setSidebar(false);
  syncSidebar();
  $("open-sidebar").focus();
  if (matchMedia("(min-width: 901px)").matches) {
    $("shell").classList.add("collapsed");
    $("open-sidebar").focus();
  } else {
    setSidebar(false);
  }
});

$("backdrop").addEventListener("click", () => setSidebar(false));

document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    $("shell").classList.remove("collapsed");
    if (matchMedia("(max-width: 900px)").matches && !$("sidebar").classList.contains("open")) {
      setSidebar(true);
    }
    $("search").focus();
    $("search").select();
    return;
  }
  if (event.key === "Escape") {
    const effortPopover = $("thinking-effort-popover");
    if (effortPopover && !effortPopover.hidden) {
      event.preventDefault();
      setThinkingEffortOpen(false, true);
      return;
    }
    if (activeMenu || !$("connection-popover")?.hidden || openStatsAnchor) {
      closeFloatingMenus();
      return;
    }
    if (!$("preferences").open && $("sidebar").classList.contains("open")) {
      setSidebar(false);
    }
  }
});

input.addEventListener("keydown", event => {
  if (event.key === "Enter" && ($("enter-mode").value === "enter" || event.ctrlKey || event.metaKey) && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

input.addEventListener("input", () => {
  resizeInput();
  updateControls();
});

document.querySelectorAll("[data-prompt]").forEach(el => el.addEventListener("click", () => {
  if (state.busy) return;
  input.value = el.dataset.prompt;
  resizeInput();
  updateControls();
  input.focus();
}));

$("theme").addEventListener("click", () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
$("model").addEventListener("change", () => {
  state.lastSelectedModel = $("model").value;
  try { localStorage.setItem("ai-app-model", $("model").value); } catch {}
  syncIndicators();
  updateControls();
});

try { localStorage.removeItem("ai-app-mode"); } catch {}

$("refresh-models").addEventListener("click", async () => {
  try {
    await loadModels();
    status(state.chatModels.length + " model(s) ready.");
  } catch (error) {
    status(error.message, true);
    scheduleNextCheck();
  }
});

try {
  applyTheme(localStorage.getItem("ai-app-theme") || "system");
} catch {
  applyTheme("system");
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = Math.max(46, Math.min(180, input.scrollHeight)) + "px";
}
input.addEventListener("input", resizeInput);
window.addEventListener("resize", resizeInput, {passive:true});
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
}

$("appearance").onchange = () => applyTheme($("appearance").value);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if ($("appearance").value === "system") applyTheme("system");
});

function updateProfile() {
  const name = $("display-name").value.trim();
  $("greeting").textContent = name ? "Hello, " + name + "." : "What can I help you with?";
  $("profile").textContent = name || "My workspace";
  $("avatar").textContent = Array.from(name)[0]?.toUpperCase() || "T";
}

for (const id of ["display-name", "enter-mode"]) {
  try { $(id).value = localStorage.getItem("ai-app-" + id) ?? $(id).value; } catch {}
  $(id).addEventListener("change", () => {
    try { localStorage.setItem("ai-app-" + id, $(id).value); } catch {}
    updateProfile();
  });
}

updateProfile();

$("settings").onclick = () => {
  lastModalTrigger = document.activeElement;
  closeFloatingMenus();
  const discovered = state.chatModels.length ? state.chatModels.map(formatModelName).join(", ") : "None detected";
  const backendLabel = $("conn-detail-backend")?.textContent || "Local backend";
  $("model-summary").textContent = backendLabel + " · " + discovered;
  $("preferences").showModal();
  const firstFocus = $("preferences").querySelector("button, input, select");
  firstFocus?.focus();
};
matchMedia("(max-width:720px)").addEventListener("change", () => {
  $("sidebar").classList.remove("open");
  syncSidebar();
});
syncSidebar();
let attachment = null, fileVersion = 0;

$("preferences").addEventListener("keydown", event => trapDialogFocus($("preferences"), event));

$("preferences").addEventListener("close", () => {
  if (lastModalTrigger && typeof lastModalTrigger.focus === "function") {
    lastModalTrigger.focus();
    lastModalTrigger = null;
  }
});

$("preview-download")?.addEventListener("click", () => {
  if (activePreviewArtifact) downloadArtifact(activePreviewArtifact, $("preview-download"));
});

$("artifact-preview")?.addEventListener("close", revokePreviewUrl);

matchMedia("(min-width: 901px)").addEventListener("change", event => {
  if (event.matches) {
    document.querySelector("main").inert = false;
    $("sidebar").classList.remove("open");
    $("backdrop").hidden = true;
  }
});

let attachment = null;
let fileVersion = 0;
let attachmentReading = false;

async function normalizeTFMImage(file) {
  if (file.size < 1 || file.size > 10 * 1024 * 1024) throw Error("Choose an image under 10 MB.");
  const image = await createImageBitmap(file);
  try {
    if (image.width * image.height > 40_000_000 || !image.width || !image.height) {
      throw Error("Image dimensions are too large.");
    }
    const scale = Math.min(1, 1024 / Math.max(image.width, image.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) throw Error("Image preparation unavailable in this browser.");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const prefix = "data:image/jpeg;base64,";
    let url = canvas.toDataURL("image/jpeg", 0.92);
    if (url.length > 1_333_000) url = canvas.toDataURL("image/jpeg", 0.75);
    if (!url.startsWith(prefix) || url.length > 1_398_000) throw Error("Prepared image exceeds 1 MB.");
    const name = (file.name.replace(/[\r\n\x00-\x1f]/g, "_").replace(/\.[^.]+$/, "").slice(0, 240) || "image") + ".jpg";
    return { kind: "image", name, base64: url.slice(prefix.length) };
  } finally { image.close(); }
}

function renderTFMAttachment() {
  const preview = $("attachment-preview");
  $("attachment-bar").hidden = !attachment;
  $("attachment-name").textContent = attachment?.name || "";
  $("remove-file").hidden = !attachment;
  preview.hidden = attachment?.kind !== "image";
  if (preview.hidden) preview.removeAttribute("src");
  else preview.src = "data:image/jpeg;base64," + attachment.base64;
  updateControls();
}

function clearAttachment() {
  fileVersion++;
  attachmentReading = false;
  attachment = null;
  $("file").value = "";
  renderTFMAttachment();
}

$("file").onchange = async () => {
  const file = $("file").files[0];
  const version = ++fileVersion;
  if (!file) { clearAttachment(); return; }
  attachment = null;
  attachmentReading = true;
  renderTFMAttachment();
  try {
    let prepared;
    if (/^image\/(png|jpeg|webp)$/i.test(file.type) || /\.(png|jpe?g|webp)$/i.test(file.name)) {
      if (!window.workspaceFetch || state.execution === "worker") throw Error("Image chat requires the direct Supabase/Ollama backend.");
      prepared = await normalizeTFMImage(file);
    } else {
      if (file.size > 48000) throw Error("Choose a text file under 48 KB.");
      const fileText = await file.text();
      if (fileText.includes("\u0000")) throw Error("Only UTF-8 text and PNG/JPEG/WebP images are supported.");
      prepared = { name: file.name, text: fileText };
    }
    if (version !== fileVersion) return;
    attachment = prepared;
    attachmentReading = false;
    renderTFMAttachment();
  } catch (error) {
    if (version !== fileVersion) return;
    clearAttachment();
    status(error.message, true);
  }
};

$("remove-file").onclick = clearAttachment;
$("attach").onclick = () => $("file").click();

window.addEventListener("workspace-project", () => {
  if (!state.busy) {
    newChat();
    refresh().catch(e => status(e.message, true));
  }
});

window.addEventListener("workspace-sync", async () => {
  try {
    const id = state.selected;
    await refresh();
    if (state.busy) return;
    if (!state.chatModels.length || state.execution === "worker") {
      await loadModels().catch(() => {});
    }
    if (id) {
      const chat = await api("/api/chats/" + id);
      if (state.selected === id && !state.busy) showChat(chat, true);
    }
  } catch (error) {
    status(error.message, true);
  }
});

updateControls();
resizeInput();
checkConnection();
