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
  generationPhase: "",
  generationState: "idle", // idle | preparing | generating | completed | cancelled | failed
  lastOutcome: "",
  fork: null,
  reconnectTimer: 0,
  reconnectAttempt: 0,
  drafts: new Map(),
  statsMap: new Map(),
  deletedChatIds: new Set(),
  cancelReason: "",
  interruptedReason: "",
  modelPreference: null,
  attachedResources: [],
  selectedCapability: null,
  activePluginPackage: null,
  pendingPluginRequirementSelection: null,
  activeRequestId: null, // Track current request ID for deduplication
  chatGenerations: new Map(), // chatId -> { state, requestId, phase, cancelFn, controller }
  pendingNewChatGen: null,
};

function getChatGenState(chatId) {
  if (!chatId) return state.pendingNewChatGen;
  return state.chatGenerations.get(chatId) || null;
}

function getSelectedGenState() {
  return getChatGenState(state.selected);
}

function isCurrentChatGenerating() {
  const g = getSelectedGenState();
  return Boolean(g && (g.state === "preparing" || g.state === "generating" || g.state === "cancelling"));
}

function setChatGenState(chatId, patch) {
  if (!chatId) {
    state.pendingNewChatGen = { ...(state.pendingNewChatGen || { state: "idle", requestId: null, phase: "" }), ...patch };
    return state.pendingNewChatGen;
  }
  const prev = state.chatGenerations.get(chatId) || { state: "idle", requestId: null, phase: "" };
  const next = { ...prev, ...patch };
  state.chatGenerations.set(chatId, next);
  return next;
}

function clearChatGenState(chatId, expectedRequestId = null) {
  if (!chatId) {
    if (!expectedRequestId || state.pendingNewChatGen?.requestId === expectedRequestId) {
      state.pendingNewChatGen = null;
    }
    return;
  }
  const cur = state.chatGenerations.get(chatId);
  if (!cur) return;
  if (expectedRequestId && cur.requestId && cur.requestId !== expectedRequestId) return;
  state.chatGenerations.delete(chatId);
}

const $ = id => document.getElementById(id);
const history = $("history");
const messages = $("messages");
const input = $("message");

let activeMenu = null;
let openStatsAnchor = null;
let lastModalTrigger = null;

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
  return String(title || "")
    .replace(/\s*\[TFM_IMAGE:[^\n]*$/i, "")
    .replace(/^#{1,6}\s+/, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .trim();
}

function formatModelName(raw) {
  if (!raw) return "Auto";
  if (/^Qwen3.*\.gguf$/i.test(raw)) return "TFA 1.1";
  if (raw === instantId) return "TFA 1.1 Instant";
  if (raw === thinkingId) return "TFA 1.1 Thinking";
  return raw;
}

function clearPreviousOutcome(article) {
  article.querySelector(".msg-actions")?.replaceChildren();
  article.querySelector(".msg-incomplete-note")?.remove();
  article.querySelector(".msg-inline-error")?.remove();
}

function describeIncompleteStats(stats, available) {
  if (available === false) return null;
  if (!stats || typeof stats !== "object") return null;
  const term = String(stats.termination_reason || stats.error_code || "");
  const doneReason = String(stats.done_reason || "");
  if (stats.truncated || doneReason === "length" || term === "token_budget_exhausted") {
    return {
      isIncomplete: true,
      canContinue: true,
      label: "This answer is incomplete."
    };
  }
  if (stats.cancelled) return {isIncomplete: false, canContinue: true, label: ""};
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
  const textEl = $("toast-text");
  const iconEl = $("toast-icon");
  const closeBtn = $("toast-close");
  if (!toast || !text) return;
  clearTimeout(toastTimer);
  const isError = tone === true || tone === "error";
  if (textEl) textEl.textContent = text;
  else toast.textContent = text;
  toast.classList.toggle("is-error", isError);
  if (iconEl) {
    iconEl.innerHTML = isError
      ? '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><line x1="12" y1="8" x2="12" y2="12"/><circle cx="12" cy="16" r=".6" fill="currentColor"/></svg>'
      : '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>';
  }
  if (closeBtn) closeBtn.hidden = !isError;
  toast.hidden = false;
  announceSr(text);
  if (!isError) {
    toastTimer = setTimeout(() => {
      toast.hidden = true;
    }, 3000);
  }
}

$("toast-close")?.addEventListener("click", () => {
  clearTimeout(toastTimer);
  if ($("toast")) $("toast").hidden = true;
});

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
function status(text, tone = false, announcement = text) {
  const live = $("status-announcement");
  if (live && live.textContent !== announcement) live.textContent = announcement;
  if (text && (tone === true || tone === "error")) {
    showToast(text, "error");
  } else if (text && /^(?:Chat |Conversation |Moved |Removed |Copied |Preferences |Memory |File )/i.test(text)) {
    showToast(text, "info");
  }
}

async function api(path, options = {}) {
  const response = await (window.workspaceFetch || fetch)(path, options);
  const text = await response.text();
  let data = {};
  if (text) {
    try { data = JSON.parse(text); } catch { data = { error: text }; }
  }
  if (!response.ok) {
    const code = data.detail?.code || data.code || "";
    const err = new Error(Object.hasOwn(modelErrors, code) ? modelErrors[code] :
      sanitizeServerError(data.error || (typeof data.detail === "string" && data.detail) || ("Request failed (" + response.status + ")")));
    err.code = code;
    err.httpStatus = response.status;
    throw err;
  }
  return data;
}

// Map server errors to concise, user-friendly messages. Raw server details
// (Jinja stack traces, HTTP bodies, internal exceptions) are never displayed
// to the user; they are logged by the backend instead.
function sanitizeServerError(message) {
  const msg = String(message || "");
  const lower = msg.toLowerCase();
  // Jinja / template validation errors from llama-server
  if (/jinja|template|after the optional system|conversation roles must alternate|invalid conversation/i.test(lower)) {
    return "Invalid conversation context. Please retry or start a new chat.";
  }
  // Model not found / unavailable
  if (/model not found|model_unavailable|no model loaded|model is not loaded/i.test(lower)) {
    return "Model unavailable. Please check Settings → Models.";
  }
  // Connection issues
  if (/connection|connect|offline|unreachable|502|503|network/i.test(lower)) {
    return "Connection interrupted. Please try again.";
  }
  // Context window exceeded
  if (/context|context length|context window|token limit|too many tokens/i.test(lower)) {
    return "This request is too long to process in full.";
  }
  // Timeout
  if (/timeout|timed out|504/i.test(lower)) {
    return "Inference timed out. Please try again.";
  }
  // GPU memory
  if (/gpu|vram|out of memory|memory exhausted|cuda/i.test(lower)) {
    return "There is not enough memory to finish this request.";
  }
  // Generic fallback - never expose raw server details
  return "Something went wrong while generating the response.";
}

// Return a user-friendly message for a caught error, with optional context
// (e.g. "retry" vs "chat"). Technical details are not exposed to the user.
function getFriendlyErrorMessage(error, context = "") {
  const code = String(error.code || "");
  const msg = String(error.message || "");
  const lower = msg.toLowerCase();

  if (error.httpStatus === 401 || /auth|401|403/i.test(lower)) return "Authentication failed. Please check your settings.";
  if (error.httpStatus === 429 || /busy|concurrent|rate limit/i.test(lower)) return "Server is busy. Please wait and try again.";
  if (Object.hasOwn(modelErrors, code)) return modelErrors[code];
  if (/cancelled|stopped/i.test(code)) return "Generation stopped.";
  if (code === "token_budget_exhausted") return "The answer is incomplete.";
  if (code === "model_warming_up") return "Model is still warming up. Please try again in a moment.";
  if (code === "model_not_found") return "Model unavailable. Please check Settings → Models.";
  if (context === "retry") return "Couldn't regenerate this response. Try again.";
  if (!navigator.onLine) return "Connection lost. Please try again.";

  // Use sanitized server error (never raw details)
  return sanitizeServerError(msg) || "Something went wrong while generating the response.";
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

function closeFloatingMenus() {
  showPicker(null);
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

  const shareItem = document.createElement("button");
  shareItem.type = "button";
  shareItem.setAttribute("role", "menuitem");
  shareItem.textContent = "Share";
  shareItem.addEventListener("click", async () => {
    closeFloatingMenus();
    try {
      const full = await api("/api/chats/" + chat.id);
      const md = (full.messages || []).map(m => `### ${m.role === "user" ? "User" : "ThinkFrame AI"}\n${m.content}`).join("\n\n");
      await navigator.clipboard.writeText(`# ${full.title || "Conversation"}\n\n${md}`);
      status("Conversation copied to clipboard.");
    } catch { status("Unable to copy conversation.", true); }
  });

  const pinItem = document.createElement("button");
  pinItem.type = "button";
  pinItem.setAttribute("role", "menuitem");
  pinItem.textContent = pinned.has(chat.id) ? "Unpin" : "Pin";
  pinItem.addEventListener("click", () => {
    closeFloatingMenus();
    togglePin(chat.id);
  });

  const renameItem = document.createElement("button");
  renameItem.type = "button";
  renameItem.setAttribute("role", "menuitem");
  renameItem.textContent = "Rename";
  renameItem.addEventListener("click", () => {
    closeFloatingMenus();
    beginInlineRename(row, chat);
  });

  const moveProjItem = document.createElement("button");
  moveProjItem.type = "button";
  moveProjItem.setAttribute("role", "menuitem");
  moveProjItem.textContent = "Move to project";
  moveProjItem.addEventListener("click", async () => {
    closeFloatingMenus();
    const projects = await api("/api/projects").catch(() => []);
    if (!projects.length) { status("Create a project first."); return; }
    const listStr = projects.map((p, i) => `${i + 1}. ${p.name}`).join("\n");
    const pick = window.prompt(`Move to project (enter number, or 0 for none):\n${listStr}`);
    if (pick === null) return;
    const idx = parseInt(pick, 10);
    const pid = idx > 0 && projects[idx - 1] ? projects[idx - 1].id : "";
    await api("/api/chats/" + chat.id, json("PATCH", { project_id: pid }));
    await refresh();
  });

  const branchItem = document.createElement("button");
  branchItem.type = "button";
  branchItem.setAttribute("role", "menuitem");
  branchItem.textContent = "Branch";
  branchItem.addEventListener("click", async () => {
    closeFloatingMenus();
    const branched = await api(`/api/chats/${chat.id}/branch`, json("POST", {}));
    await refresh();
    state.selected = branched.id;
    showChat(branched);
    renderHistory();
  });

  const exportItem = document.createElement("button");
  exportItem.type = "button";
  exportItem.setAttribute("role", "menuitem");
  exportItem.textContent = "Export JSON";
  exportItem.addEventListener("click", async () => {
    closeFloatingMenus();
    const full = await api("/api/chats/" + chat.id);
    const blob = new Blob([JSON.stringify(full, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = (full.title || "conversation").replace(/[^\w.-]+/g, "_") + ".json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  const archiveItem = document.createElement("button");
  archiveItem.type = "button";
  archiveItem.setAttribute("role", "menuitem");
  archiveItem.textContent = "Archive";
  archiveItem.addEventListener("click", async () => {
    closeFloatingMenus();
    await api("/api/chats/" + chat.id, json("PATCH", { archived: true }));
    if (state.selected === chat.id) newChat();
    await refresh();
    status("Conversation archived.");
  });

  const deleteItem = document.createElement("button");
  deleteItem.type = "button";
  deleteItem.className = "danger-item";
  deleteItem.setAttribute("role", "menuitem");
  deleteItem.textContent = "Delete";
  deleteItem.addEventListener("click", () => {
    closeFloatingMenus();
    openDeleteChatDialog(chat, anchor);
  });

  menu.append(shareItem, renameItem, pinItem, moveProjItem, branchItem, exportItem, archiveItem, deleteItem);
  document.body.append(menu);

  const rect = anchor.getBoundingClientRect();
  const menuW = 188;
  const left = Math.min(Math.max(8, rect.left), window.innerWidth - menuW - 8);
  const top = Math.min(rect.bottom + 4, window.innerHeight - 280);
  menu.style.left = left + "px";
  menu.style.top = top + "px";

  row.classList.add("menu-open");
  anchor.setAttribute("aria-expanded", "true");
  activeMenu = { menu, anchor };

  const items = [shareItem, renameItem, pinItem, moveProjItem, branchItem, exportItem, archiveItem, deleteItem];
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
  closeFloatingMenus();
  const query = ($("search")?.value || "").trim().toLowerCase();
  if ($("your-chats-label")) {
    $("your-chats-label").hidden = !state.chats.length;
  }
  const activeChat = state.chats.find(c => c.id === state.selected);
  if ($("conv-header-btn")) {
    const activeTitle = displayChatTitle(activeChat?.title);
    if (activeTitle) document.title = activeTitle + " \u00b7 ThinkFrame AI";
    const hasProject = Boolean(activeChat?.project_id);
    $("conv-header-btn").hidden = !activeChat;
    if ($("conv-proj-icon")) $("conv-proj-icon").hidden = !hasProject;
    if ($("conv-proj-chevron")) $("conv-proj-chevron").hidden = !hasProject;
    if ($("conv-title")) {
      $("conv-title").textContent = activeTitle || "New chat";
      $("conv-title").title = activeTitle || "New chat";
    }
    if ($("ctm-pin-label") && activeChat) {
      $("ctm-pin-label").textContent = activeChat.pinned ? "Unpin" : "Pin";
    }
    if ($("ctm-open-project")) $("ctm-open-project").hidden = !hasProject;
    if ($("ctm-remove-project")) {
      $("ctm-remove-project").hidden = !hasProject;
      if (hasProject && $("ctm-remove-project-label")) {
        const proj = (state.projects || []).find(p => p.id === activeChat.project_id);
        $("ctm-remove-project-label").textContent = proj ? `Remove from ${proj.name}` : "Remove from project";
      }
    }
    if (!activeChat && $("conv-title-menu")) $("conv-title-menu").hidden = true;
  }
  if ($("share-chat-btn")) {
    $("share-chat-btn").hidden = !activeChat;
  }

  const prevScrollTop = history.scrollTop;
  history.replaceChildren();
  if (state.chatsLoading && !state.chats.length && !query) {
    for (let i = 0; i < 6; i++) {
      const sk = document.createElement("div");
      sk.className = "chat-skeleton";
      sk.setAttribute("aria-hidden", "true");
      history.append(sk);
    }
    return;
  }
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
      const cg = state.chatGenerations.get(chat.id);
      if (cg && (cg.state === "preparing" || cg.state === "generating" || cg.state === "cancelling")) {
        const dot = document.createElement("span");
        dot.className = "chat-activity-dot";
        dot.title = "Conversation active";
        selectBtn.append(dot);
      }

      const moreBtn = document.createElement("button");
      moreBtn.type = "button";
      moreBtn.className = "chat-more";
      moreBtn.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true"><circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/></svg>';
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
  }
  if (!history.children.length) {
  }

  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "empty-history";
    empty.textContent = query ? "No matching conversations." : "Your conversations will appear here.";
    history.append(empty);
  }
  history.scrollTop = prevScrollTop;
  if (focusedChat && focusedAction) {
    const replacement = Array.from(history.querySelectorAll("button")).find(el =>
      el.dataset.chatId === focusedChat && el.dataset.chatAction === focusedAction && !el.disabled);
    (replacement || $("search")).focus({preventScroll:true});
  }
}

async function copyText(text, btn) {
  try {
    try {
      if (!window.isSecureContext || !navigator.clipboard?.writeText) throw Error();
      await navigator.clipboard.writeText(text);
    } catch {
      const active = document.activeElement;
      const selection = window.getSelection();
      const saved = selection?.rangeCount ? selection.getRangeAt(0).cloneRange() : null;
      const field = document.createElement("textarea");
      field.value = text;
      field.readOnly = true;
      field.style.cssText = "position:fixed;left:-9999px;top:0";
      (active?.closest("dialog[open]") || document.body).append(field);
      try {
        field.select();
        if (!document.execCommand("copy")) throw Error();
      } finally {
        field.remove();
        active?.focus({preventScroll:true});
        if (saved) { selection.removeAllRanges(); selection.addRange(saved); }
      }
    }
    if (btn) {
      const orig = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = orig; }, 1500);
    } else {
      status("Copied to clipboard.");
    }
    return true;
  } catch {
    status("Clipboard unavailable. Select text manually to copy.", true);
    return false;
  }
}

const _CHATS_CACHE_KEY = "tf-chats-cache-v1";
let _refreshInFlight = null;
let _refreshSeq = 0;
let _loadingMoreChats = false;
const _chatsSyncChannel = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("tf-chats-sync") : null;

function _saveChatsCache(chats, nextCursor = null) {
  try {
    const slim = (chats || []).slice(0, 60).map(c => ({
      id: c.id,
      title: c.title,
      pinned: Boolean(c.pinned),
      archived: Boolean(c.archived),
      project_id: c.project_id || null,
      created_at: c.created_at,
      updated_at: c.updated_at,
    }));
    localStorage.setItem(_CHATS_CACHE_KEY, JSON.stringify({ chats: slim, nextCursor, ts: Date.now() }));
  } catch {}
}

function hydrateChatsFromCache() {
  try {
    const raw = localStorage.getItem(_CHATS_CACHE_KEY);
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed?.chats) && parsed.chats.length) {
      state.chats = parsed.chats;
      state.chatsNextCursor = parsed.nextCursor || null;
      state.chatsLoading = false;
      renderHistory();
      return true;
    }
  } catch {}
  return false;
}

async function refresh(opts = {}) {
  if (_refreshInFlight && !opts.force) return _refreshInFlight;
  const seq = ++_refreshSeq;
  if (!state.chats.length) {
    state.chatsLoading = true;
    renderHistory();
  }
  const run = (async () => {
    try {
      const chatsRes = await api("/api/chats?limit=30");
      if (seq !== _refreshSeq) return;
      const fresh = Array.isArray(chatsRes) ? chatsRes : (chatsRes?.chats || []);
      state.chats = fresh;
      state.chatsNextCursor = chatsRes?.next_cursor || null;
      state.chatsLoading = false;
      if (window.workspaceFetch) {
        pinned = new Set(state.chats.filter(c => c.pinned).map(c => c.id));
      }
      _saveChatsCache(state.chats, state.chatsNextCursor);
      renderHistory();
      if (!opts.fromBroadcast) {
        try { _chatsSyncChannel?.postMessage({ type: "refresh" }); } catch {}
      }
    } finally {
      state.chatsLoading = false;
      _refreshInFlight = null;
    }
  })();
  _refreshInFlight = run;
  return run;
}

async function archivedChats() {
  const chats = new Map();
  const cursors = new Set();
  let cursor = "";
  do {
    cursors.add(cursor);
    const page = await api("/api/chats?include_archived=true&archived_only=true&limit=100" +
      (cursor ? "&cursor=" + encodeURIComponent(cursor) : ""));
    for (const chat of Array.isArray(page) ? page : page?.chats || []) {
      if (chat.archived) chats.set(chat.id, chat);
    }
    cursor = page?.next_cursor;
  } while (cursor && !cursors.has(cursor));
  return [...chats.values()];
}

async function loadMoreChats() {
  if (_loadingMoreChats || !state.chatsNextCursor) return;
  _loadingMoreChats = true;
  const cursor = state.chatsNextCursor;
  const seq = _refreshSeq;
  try {
    const res = await api(`/api/chats?limit=30&cursor=${encodeURIComponent(state.chatsNextCursor)}`);
    if (seq !== _refreshSeq || cursor !== state.chatsNextCursor) return;
    const more = Array.isArray(res) ? res : (res?.chats || []);
    if (more.length) {
      const seen = new Set(state.chats.map(c => c.id));
      for (const c of more) {
        if (!seen.has(c.id)) {
          seen.add(c.id);
          state.chats.push(c);
        }
      }
      state.chatsNextCursor = res?.next_cursor || null;
      renderHistory();
    } else {
      state.chatsNextCursor = null;
    }
  } catch {} finally {
    _loadingMoreChats = false;
  }
}

$("history")?.addEventListener("scroll", () => {
  const h = $("history");
  if (!h || !state.chatsNextCursor) return;
  if (h.scrollHeight - h.scrollTop - h.clientHeight < 120) {
    loadMoreChats();
  }
});

_chatsSyncChannel?.addEventListener("message", ev => {
  if (ev?.data?.type === "refresh") {
    refresh({ force: true, fromBroadcast: true }).catch(() => {});
  }
});

const _pendingAutoTitleIds = new Set();
function _pollAutoTitle(chatId) {
  if (!chatId || _pendingAutoTitleIds.has(chatId) || state.deletedChatIds.has(chatId)) return;
  _pendingAutoTitleIds.add(chatId);
  const delays = [350, 900, 1800, 3500, 6000];
  let attempt = 0;
  const tick = async () => {
    if (state.deletedChatIds.has(chatId)) {
      _pendingAutoTitleIds.delete(chatId);
      return;
    }
    try {
      const current = state.chats.find(c => c.id === chatId);
      if (!current) return _pendingAutoTitleIds.delete(chatId);
      const previous = current.title;
      const chat = await api("/api/chats/" + encodeURIComponent(chatId) + "/title");
      const entry = state.chats.find(c => c.id === chatId);
      if (!entry || entry.title !== previous || state.deletedChatIds.has(chatId)) {
        return _pendingAutoTitleIds.delete(chatId);
      }
      if (chat.title && chat.title !== previous) {
        entry.title = chat.title;
        _saveChatsCache(state.chats, state.chatsNextCursor);
        renderHistory();
        try { _chatsSyncChannel?.postMessage({ type: "refresh" }); } catch {}
      }
      entry.title_pending = chat.pending;
      if (!chat.pending) return _pendingAutoTitleIds.delete(chatId);
    } catch {}
    if (++attempt < delays.length) {
      setTimeout(tick, delays[attempt]);
    } else {
      _pendingAutoTitleIds.delete(chatId);
    }
  };
  setTimeout(tick, delays[0]);
}

// Unified Conversation Scroll Controller
let userScrolledUp = false;
const transcript = $("transcript");
const jumpBtn = $("jump");
let lastTranscriptTop = 0;

function getMaxScrollTop() {
  return Math.max(0, transcript.scrollHeight - transcript.clientHeight);
}

function setJumpVisible(visible) {
  if (!jumpBtn || jumpBtn.classList.contains("visible") === visible) return;
  jumpBtn.classList.toggle("hidden", !visible);
  jumpBtn.classList.toggle("visible", visible);
}

function updateJumpButton() {
  if (!transcript || !jumpBtn) return;
  // The button occupies 44px in the composer row. Account for that extra
  // height so showing/hiding it cannot flip the threshold back and forth.
  const distance = getMaxScrollTop() - transcript.scrollTop;
  const shown = jumpBtn.classList.contains("visible");
  setJumpVisible($("welcome").hidden && distance > (shown ? 96 : 120));
}

function scrollToBottom() {
  if (!transcript) return;
  userScrolledUp = false;
  setJumpVisible(false);
  // Measure after removing the button row, including the current draft height.
  transcript.scrollTop = getMaxScrollTop();
  lastTranscriptTop = transcript.scrollTop;
}

function handleAutoScroll(force = false) {
  if (!transcript) return;
  if (!force && transcript.scrollTop < lastTranscriptTop - 1 && getMaxScrollTop() - transcript.scrollTop > 2) {
    userScrolledUp = true;
  }
  if (force || !userScrolledUp) scrollToBottom();
  else updateJumpButton();
}

if (transcript) {
  transcript.addEventListener("wheel", event => {
    if (event.deltaY < 0 && Math.abs(event.deltaY) > Math.abs(event.deltaX)) userScrolledUp = true;
  }, {passive:true});
  let touchY;
  transcript.addEventListener("touchstart", e => {touchY=e.touches[0]?.clientY;}, {passive:true});
  transcript.addEventListener("touchmove", e => {
    const y=e.touches[0]?.clientY;
    if (y>touchY+1) userScrolledUp=true;
    touchY=y;
  }, {passive:true});
  transcript.addEventListener("scroll", () => {
    const previous=lastTranscriptTop;
    lastTranscriptTop=transcript.scrollTop;
    const distance=getMaxScrollTop()-lastTranscriptTop;
    if(distance<=2 || (lastTranscriptTop>previous && distance<=24)) userScrolledUp=false;
    else if(lastTranscriptTop<previous-1) userScrolledUp=true;
    updateJumpButton();
  }, {passive:true});

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (!$("welcome").hidden || !transcript.clientHeight) {
        setJumpVisible(false);
        return;
      }
      handleAutoScroll();
    });
    ro.observe(transcript);
    if (messages) ro.observe(messages);
  }
}

jumpBtn?.addEventListener("click", scrollToBottom);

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
  const previous = pdfPreviewState;
  pdfPreviewState = { doc: null, page: 1, scale: 1.15, rendering: false };
  previous.task?.cancel();
  previous.doc?.destroy().catch(() => {});
  $("pdf-canvas-host")?.replaceChildren();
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

let pdfPreviewState = { doc: null, page: 1, scale: 1.15, rendering: false };
let _pdfjsLibPromise = null;

async function _loadPdfJs() {
  if (!_pdfjsLibPromise) {
    _pdfjsLibPromise = import("/vendor/pdfjs/pdf.min.mjs").then(lib => {
      lib.GlobalWorkerOptions.workerSrc = "/vendor/pdfjs/pdf.worker.min.mjs";
      return lib;
    });
  }
  return _pdfjsLibPromise;
}

async function _renderPdfPages() {
  const doc = pdfPreviewState.doc;
  const host = $("pdf-canvas-host");
  const statusEl = $("pdf-preview-status");
  if (!doc || !host) return;
  const preview = pdfPreviewState;
  if (preview.rendering) return;
  const scale = preview.scale;
  const selectedPage = preview.page;
  preview.rendering = true;
  try {
    host.replaceChildren();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (let p = 1; p <= doc.numPages; p++) {
      const page = await doc.getPage(p);
      if (preview !== pdfPreviewState || scale !== preview.scale) return;
      const viewport = page.getViewport({ scale });
      const canvas = document.createElement("canvas");
      canvas.className = "pdf-page-canvas";
      canvas.dataset.pageNumber = String(p);
      canvas.width = Math.floor(viewport.width * dpr);
      canvas.height = Math.floor(viewport.height * dpr);
      canvas.style.width = `${Math.floor(viewport.width)}px`;
      canvas.style.height = `${Math.floor(viewport.height)}px`;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      host.append(canvas);
      preview.task = page.render({ canvasContext: ctx, viewport });
      await preview.task.promise;
      preview.task = null;
      if (preview !== pdfPreviewState || scale !== preview.scale) return;
      if (p === 1) host.hidden = false;
      if (p === selectedPage && p > 1) canvas.scrollIntoView({ block: "start" });
    }
    if (statusEl) statusEl.hidden = true;
    host.hidden = false;
    _updatePdfToolbar();
  } catch (err) {
    if (preview !== pdfPreviewState || scale !== preview.scale) return;
    if (statusEl) {
      statusEl.textContent = err?.message || "Failed to render PDF preview.";
      statusEl.hidden = false;
    }
  } finally {
    preview.task = null;
    preview.rendering = false;
    if (preview === pdfPreviewState && scale !== preview.scale) void _renderPdfPages();
  }
}

function _updatePdfToolbar() {
  const doc = pdfPreviewState.doc;
  const total = doc ? doc.numPages : 1;
  if ($("pdf-page-info")) $("pdf-page-info").textContent = `Page ${pdfPreviewState.page} of ${total}`;
  if ($("pdf-zoom-info")) $("pdf-zoom-info").textContent = `${Math.round(pdfPreviewState.scale * 100)}%`;
  if ($("pdf-prev-page")) $("pdf-prev-page").disabled = pdfPreviewState.page <= 1;
  if ($("pdf-next-page")) $("pdf-next-page").disabled = pdfPreviewState.page >= total;
}

function _scrollToPdfPage(num) {
  const doc = pdfPreviewState.doc;
  const host = $("pdf-canvas-host");
  if (!doc || !host) return;
  const clamped = Math.max(1, Math.min(doc.numPages, num));
  pdfPreviewState.page = clamped;
  _updatePdfToolbar();
  const target = host.querySelector(`canvas[data-page-number="${clamped}"]`);
  target?.scrollIntoView({ behavior: "smooth", block: "start" });
}

$("pdf-prev-page")?.addEventListener("click", () => _scrollToPdfPage(pdfPreviewState.page - 1));
$("pdf-next-page")?.addEventListener("click", () => _scrollToPdfPage(pdfPreviewState.page + 1));
$("pdf-zoom-in")?.addEventListener("click", () => {
  pdfPreviewState.scale = Math.min(2.5, Number((pdfPreviewState.scale + 0.2).toFixed(2)));
  _renderPdfPages();
});
$("pdf-zoom-out")?.addEventListener("click", () => {
  pdfPreviewState.scale = Math.max(0.6, Number((pdfPreviewState.scale - 0.2).toFixed(2)));
  _renderPdfPages();
});
$("pdf-canvas-host")?.addEventListener("scroll", () => {
  const host = $("pdf-canvas-host");
  if (!host || !pdfPreviewState.doc) return;
  const canvases = [...host.querySelectorAll(".pdf-page-canvas")];
  const mid = host.scrollTop + host.clientHeight * 0.35;
  for (const c of canvases) {
    if (c.offsetTop + c.offsetHeight >= mid) {
      const p = Number(c.dataset.pageNumber || 1);
      if (p !== pdfPreviewState.page) {
        pdfPreviewState.page = p;
        _updatePdfToolbar();
      }
      break;
    }
  }
});

async function previewArtifact(artifact, triggerBtn) {
  if (!artifact?.id) return;
  const orig = triggerBtn?.textContent || "Preview";
  const frame = $("preview-frame");
  const pdfControls = $("pdf-preview-controls");
  const pdfHost = $("pdf-canvas-host");
  const pdfStatus = $("pdf-preview-status");
  try {
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Loading…";
    }
    revokePreviewUrl();
    const preview = pdfPreviewState;
    if (pdfControls) pdfControls.hidden = true;
    if (pdfHost) { pdfHost.hidden = true; pdfHost.replaceChildren(); }
    if (pdfStatus) pdfStatus.hidden = true;
    if (frame) frame.hidden = false;
    activePreviewArtifact = artifact;

    $("preview-title").textContent = artifact.filename || "Document Preview";
    const metaParts = [
      String(artifact.format || "pdf").toUpperCase(),
      formatBytesLabel(artifact.size_bytes),
      artifact.page_count ? artifact.page_count + (artifact.page_count === 1 ? " page" : " pages") : ""
    ].filter(Boolean);
    $("preview-meta").textContent = metaParts.join(" · ");

    const fmt = String(artifact.format || "").toLowerCase();
    const textFormats = new Set(["txt", "md", "csv", "json", "html", "py", "js", "ts", "css", "sql", "xml", "yaml", "yml", "svg"]);
    const imageFormats = new Set(["png", "jpg", "jpeg", "webp", "gif"]);
    if (fmt === "pdf") {
      if (frame) frame.hidden = true;
      if (pdfControls) pdfControls.hidden = false;
      if (pdfStatus) { pdfStatus.textContent = "Rendering PDF pages…"; pdfStatus.hidden = false; }
      $("artifact-preview").showModal();
      const [pdfjs, blob] = await Promise.all([_loadPdfJs(), fetchArtifactBlob(artifact)]);
      const buf = new Uint8Array(await blob.arrayBuffer());
      const doc = await pdfjs.getDocument({ data: buf }).promise;
      if (preview !== pdfPreviewState) {
        await doc.destroy();
        return;
      }
      pdfPreviewState.doc = doc;
      pdfPreviewState.page = 1;
      await _renderPdfPages();
      return;
    } else if (imageFormats.has(fmt)) {
      const blob = await fetchArtifactBlob(artifact);
      activePreviewUrl = URL.createObjectURL(blob);
      frame.removeAttribute("src");
      frame.srcdoc = `<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0f172a;padding:16px}img{max-width:100%;max-height:92vh;border-radius:8px;box-shadow:0 4px 20px rgba(0,0,0,.4)}</style></head><body><img src="${activePreviewUrl}" alt="Chart preview"></body></html>`;
    } else if (textFormats.has(fmt)) {
      const blob = await fetchArtifactBlob(artifact);
      const rawText = await blob.text();
      if (fmt === "html" || fmt === "svg") {
        activePreviewUrl = URL.createObjectURL(new Blob([rawText], { type: fmt === "svg" ? "image/svg+xml" : "text/html" }));
        frame.removeAttribute("srcdoc");
        frame.src = activePreviewUrl;
      } else {
        const esc = rawText.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        frame.removeAttribute("src");
        frame.srcdoc = `<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;padding:18px;font:13px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace;background:#0f172a;color:#e2e8f0;white-space:pre-wrap;word-break:break-word}</style></head><body>${esc}</body></html>`;
      }
    } else {
      const escName = String(artifact.filename || "document").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      frame.removeAttribute("src");
      frame.srcdoc = `<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;height:100vh;display:grid;place-items:center;font:14px/1.5 system-ui,sans-serif;background:#0f172a;color:#e2e8f0;text-align:center}.box{max-width:420px;padding:24px;border:1px solid #334155;border-radius:12px;background:#1e293b}h3{margin:0 0 8px;font-size:16px}p{margin:0;color:#94a3b8}</style></head><body><div class="box"><h3>${escName}</h3><p>${fmt.toUpperCase()} files cannot be rendered inline in the browser. Click <strong>Download</strong> above to open it locally.</p></div></body></html>`;
    }
    $("artifact-preview").showModal();
  } catch (error) {
    if (pdfStatus && !pdfStatus.hidden) {
      pdfStatus.textContent = error.message || "Preview failed. Click Download to open locally.";
    } else {
      status(error.message || "Preview failed.", true);
    }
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
    const unit = { PDF: "page", XLSX: "sheet", PPTX: "slide" }[fmt];
    if (unit && Number.isFinite(data.page_count) && data.page_count > 0) {
      pagesSpan.textContent = data.page_count + " " + unit + (data.page_count === 1 ? "" : "s");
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
    const previewable = new Set(["PDF", "PNG", "JPG", "JPEG", "WEBP", "GIF", "SVG", "HTML", "TXT", "MD", "CSV", "JSON", "PY", "JS", "TS", "CSS", "SQL", "XML", "YAML", "YML"]);
    downloadBtn.disabled = !ready;
    previewBtn.hidden = !previewable.has(fmt);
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

function createThinkingPanel(initial = null) {
  const element = document.createElement("div");
  element.className = "thinking-panel";
  element.dataset.state = initial?.completed ? "completed" : "preparing";
  element.dataset.expanded = "false";

  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "thinking-toggle";
  toggle.setAttribute("aria-expanded", "false");

  const dot = document.createElement("span");
  dot.className = "thinking-dot";
  dot.setAttribute("aria-hidden", "true");

  const labelEl = document.createElement("span");
  labelEl.className = "thinking-label";
  labelEl.setAttribute("role","status");
  toggle.setAttribute("aria-label","Preparing response");
  toggle.disabled = true;

  const chevron = makeSvgIcon(["M6 3.5L10.5 8L6 12.5"], "0 0 16 16", 14);
  chevron.classList.add("thinking-chevron");

  toggle.append(dot, labelEl, chevron);

  const body = document.createElement("div");
  body.className = "thinking-body";
  createThinkingPanel.serial = (createThinkingPanel.serial || 0) + 1;
  body.id = "progress-" + createThinkingPanel.serial;
  toggle.setAttribute("aria-controls", body.id);
  body.hidden = true;

  const stepsEl = document.createElement("div");
  stepsEl.className = "thinking-steps";
  body.append(stepsEl);

  element.append(toggle, body);

  const tools = {
    searching: "Searching the web",
    processing_document: "Reading document",
    analyzing_image: "Analyzing image",
    calculating: "Checking calculations",
    sections: "Processing multiple questions",
    validating: "Validating results",
    constraints: "Checking requirements",
    context: "Reviewing context",
    recovering: "Trying again",
    queued: "Waiting for available resources",
    preparing: "Preparing context",
    drafting: "Generating response",
    creating_file: "Creating file",
    creating_image: "Creating image"
  };

  let phase = initial?.completed ? "completed" : "submitted";
  const safeTitles = new Set(["Reasoning model active","Searching the web","Reviewing documents","Processing multiple questions","Checking calculations","Checking requirements","Validating results"]);
  let userPinnedState = null;
  let disclosureKey = "";
  function bindRequest(requestId) {
    if (!requestId || !/^[a-zA-Z0-9_-]{1,80}$/.test(requestId)) return;
    disclosureKey = "tfa.activity." + requestId;
    try { userPinnedState = sessionStorage.getItem(disclosureKey); } catch {}
  }
  bindRequest(initial?.requestId);
  let steps = [];

  const renderSteps = nextSteps => {
    if (!Array.isArray(nextSteps)) return;
    // Tool activity is transient. Reserve the disclosure for genuine reasoning.
    if (!nextSteps.some(s => s?.title === "Reasoning model active")) return;
    const normalized = nextSteps
      .filter(s => safeTitles.has(s?.title) && !/^0 /.test(s.detail || ""))
      .map(s => ({title:s.title, detail:/^(?:\d{1,3} (web results|document excerpts)|Question \d{1,2})$/.test(s.detail) ? s.detail : ""}));
    if (normalized.length === 0) return;
    const same = normalized.length === steps.length &&
      normalized.every((s, i) => s.title === steps[i].title && s.detail === steps[i].detail);
    if (same) return;
    steps = normalized;
    toggle.disabled = false;
    stepsEl.replaceChildren();
    for (const s of steps) {
      const item = document.createElement("div");
      item.className = "thinking-step";
      if (s.title) {
        const t = document.createElement("div");
        t.className = "thinking-step-title";
        t.textContent = s.title;
        item.append(t);
      }
      if (s.detail) {
        const d = document.createElement("div");
        d.className = "thinking-step-detail";
        d.textContent = s.detail;
        item.append(d);
      }
      stepsEl.append(item);
    }
    element.classList.toggle("has-steps", steps.length > 0);
    if (userPinnedState === "open") setExpanded(true);
  };

  const setExpanded = (next, byUser = false) => {
    const isExpanded = Boolean(next);
    if (byUser) {
      userPinnedState = isExpanded ? "open" : "closed";
      try { if(disclosureKey)sessionStorage.setItem(disclosureKey,userPinnedState); } catch {}
      if (isExpanded && transcript && getMaxScrollTop() - transcript.scrollTop > 2) userScrolledUp = true;
    }
    if (body.hidden === !isExpanded) return;
    const prevTop = transcript ? toggle.getBoundingClientRect().top : 0;
    body.hidden = !isExpanded;
    toggle.setAttribute("aria-expanded", isExpanded ? "true" : "false");
    element.dataset.expanded = isExpanded ? "true" : "false";
    if (transcript) {
      const delta = toggle.getBoundingClientRect().top - prevTop;
      if (Math.abs(delta) > 0.5) {
        transcript.scrollTop += delta;
        lastTranscriptTop = transcript.scrollTop;
      }
    }
  };

  toggle.addEventListener("click", () => {
    setExpanded(body.hidden, true);
  });

  function describe(label) {
    if (labelEl.textContent === label) return;
    labelEl.textContent = label;
    toggle.setAttribute("aria-label", label || "Preparing response");
  }
  let section = "";
  const panel = {
    element,
    bindRequest,
    update(event = {}) {
      if (["completed","failed","cancelled"].includes(phase)) return;
      const next = event.phase;
      if (!next) return;
      const question = event.thinking_summary?.find?.(s => s.title === "Processing multiple questions")?.detail;
      if (/^Question [0-9]{1,2}$/.test(question)) section = question;
      renderSteps(event.thinking_summary);
      if (next === "streaming" || next === "generating") {
        if (phase === "streaming" && !event.thinking_summary) return;
        phase = element.dataset.state = "streaming";
        element.hidden = !steps.length;
        describe(steps.length ? "Reasoning activity" : "");
        return;
      }
      if (phase === "streaming" && !section && !["reconnecting","recovering"].includes(next)) return;
      phase = element.dataset.state = next;
      element.hidden = false;
      const activity = tools[next];
      if (next === "reasoning" && event.reasoning_active === true) describe("Thinking…");
      else if (next === "reconnecting") describe("Reconnecting…");
      else if (next === "loading") describe("Getting ready…");
      else if (section && next === "sections") describe("Processing " + section.toLowerCase() + "…");
      else if (next === "validating" && !section) describe("Finalizing response\u2026");
      else if (activity) describe(activity + "…");
      else describe(section ? "Processing " + section.toLowerCase() + "…" : "Preparing response\u2026");
    },
    complete(opts = {}) {
      if (["failed","cancelled"].includes(phase)) return;
      renderSteps(opts.thinkingSummary);
      phase = element.dataset.state = "completed";
      element.hidden = !steps.length;
      const secs = opts.measured && Math.round(Number(opts.thoughtDurationS));
      describe(secs > 0 ? "Thought for " + secs + (secs === 1 ? " second" : " seconds") : (steps.length ? "Reasoning activity" : ""));
      if (userPinnedState !== "open") setExpanded(false);
    },
    fail(_, code) {
      if (phase === "completed") return;
      phase = code === "cancelled" ? "cancelled" : "failed";
      element.remove();
    },
    destroy() {
      if (phase !== "completed") element.remove();
    }
  };
  if (initial?.completed) panel.complete(initial);
  else describe("Preparing response\u2026");
  return panel;
}

function syncWelcomeState() {
  const mainEl = document.querySelector(".main");
  const w = $("welcome");
  if (mainEl && w) mainEl.classList.toggle("is-welcome", !w.hidden && !getChatIdFromUrl());
}

function addMessage(role, content, options = {}) {
  const { render = true, thinking = false, attachments = [] } = options;
  $("welcome").hidden = true;
  syncWelcomeState();

  const article = document.createElement("article");
  article.className = "message " + role;
  if (options?.messageId != null) {
    article.dataset.messageId = String(options.messageId);
  }

  const thinkingPanel = role === "assistant" && thinking ? createThinkingPanel() : null;
  if (thinkingPanel) article.append(thinkingPanel.element);

  const text = document.createElement("div");
  text.className = "message-text";
  if (role === "assistant" && render && window.renderMarkdown) {
    window.renderMarkdown(text, content, txt => copyText(txt));
    window.ThinkFrameWidgets?.enhanceContainer(text);
  } else {
    text.textContent = content;
  }

  let attWrap = null;
  if (Array.isArray(attachments) && attachments.length) {
    attWrap = document.createElement("div");
    attWrap.className = "msg-attachments";
    attachments.forEach(att => {
      if (att?.kind === "image" && att?.url) {
        const img = document.createElement("img");
        img.className = "msg-attachment-img";
        img.src = att.url;
        img.alt = att.name || "Uploaded image";
        img.loading = "lazy";
        img.onclick = () => openImageViewer(att.url, att.name || "Image");
        attWrap.append(img);
      }
    });
    if (!attWrap.children.length) attWrap = null;
  }

  if (role === "user" && attWrap && !String(content || "").trim()) {
    text.hidden = true;
  }

  const artifactList = document.createElement("div");
  artifactList.className = "artifact-list";
  artifactList.hidden = true;

  const actions = document.createElement("div");
  actions.className = "msg-actions";

  if (attWrap) article.append(attWrap);
  article.append(text, artifactList, actions);
  messages.append(article);
  // History positioning is handled once after all saved messages are mounted.
  if (options.messageId == null) handleAutoScroll();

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
      handleAutoScroll();
      return card;
    },
    setThinking(visible, label = "Thinking...", patch = {}) {
      if (!thinkingPanel) return;
      thinkingPanel.update({ visible, label, ...patch });
    }
  };
}

function makeIconActionBtn(svgPaths, label, onClick, className = "msg-icon-btn") {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = className;
  btn.title = label;
  btn.setAttribute("aria-label", label);
  btn.append(makeSvgIcon(svgPaths, "0 0 24 24", 18));
  btn.addEventListener("click", onClick);
  return btn;
}

const ICONS = {
  copy: ["M9 9h10v10H9z", "M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"],
  check: ["M20 6L9 17l-5-5"],
  edit: ["M12 20h9", "M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"],
  thumbUp: ["M7 10v12", "M15 5.88L14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"],
  thumbDown: ["M17 14V2", "M9 18.12L10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"],
  speaker: ["M11 5L6 9H2v6h4l5 4V5z", "M15.54 8.46a5 5 0 0 1 0 7.07", "M19.07 4.93a10 10 0 0 1 0 14.14"],
  stop: ["M6 6h12v12H6z"],
  share: ["M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8", "M16 6l-4-4-4 4", "M12 2v13"],
  dots: ["M5 12h.01", "M12 12h.01", "M19 12h.01"],
  retry: ["M21 12a9 9 0 1 1-2.64-6.36", "M21 3v6h-6"],
  branch: ["M6 3v12", "M18 9a3 3 0 1 0 0-6 3 3 0 0 0 0 6z", "M6 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6z", "M18 9a9 9 0 0 1-9 9"],
  folderAdd: ["M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z", "M12 11v6", "M9 14h6"]
};

function formatMessageTimestamp(isoStr) {
  if (!isoStr) return "Just now";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return "Just now";
  const now = new Date();
  const timeStr = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (d.toDateString() === now.toDateString()) return `Today, ${timeStr}`;
  const yest = new Date(now.getTime() - 86400000);
  if (d.toDateString() === yest.toDateString()) return `Yesterday, ${timeStr}`;
  return `${d.toLocaleDateString([], { month: "short", day: "numeric" })}, ${timeStr}`;
}

function buildVersionNav(versions, selectedVersion, messageId, ariaLabel = "Message versions") {
  const versionList = Array.isArray(versions) ? versions : [];
  if (versionList.length <= 1 || messageId == null || !state.selected) return null;
  const nav = document.createElement("div");
  nav.className = "version-nav";
  nav.setAttribute("aria-label", ariaLabel);
  const prevBtn = document.createElement("button");
  prevBtn.type = "button";
  prevBtn.className = "version-btn";
  prevBtn.textContent = "‹";
  prevBtn.title = "Previous version";
  prevBtn.setAttribute("aria-label", "Previous version");
  prevBtn.disabled = selectedVersion <= 0;

  const counter = document.createElement("span");
  counter.className = "version-counter";
  counter.textContent = `${selectedVersion + 1} / ${versionList.length}`;

  const nextBtn = document.createElement("button");
  nextBtn.type = "button";
  nextBtn.className = "version-btn";
  nextBtn.textContent = "›";
  nextBtn.title = "Next version";
  nextBtn.setAttribute("aria-label", "Next version");
  nextBtn.disabled = selectedVersion >= versionList.length - 1;

  const ownerChat = state.selected;
  const switchVersion = async nextIdx => {
    if (state.busy || !nav.isConnected || state.selected !== ownerChat ||
        nextIdx < 0 || nextIdx >= versionList.length) return;
    prevBtn.disabled = nextBtn.disabled = true;
    try {
      const updated = await api(`/api/chats/${ownerChat}/messages/${messageId}/version`, json("POST", {
        version_index: nextIdx, source_version_id: versionList[selectedVersion]?.version_id
      }));
      if (nav.isConnected && state.selected === ownerChat && !state.controller) showChat(updated, true);
    } catch (e) {
      if (nav.isConnected && state.selected === ownerChat) status(e.message || "Couldn't switch version.", true);
    } finally {
      prevBtn.disabled = selectedVersion <= 0;
      nextBtn.disabled = selectedVersion >= versionList.length - 1;
    }
  };
  prevBtn.onclick = () => switchVersion(selectedVersion - 1);
  nextBtn.onclick = () => switchVersion(selectedVersion + 1);
  nav.append(prevBtn, counter, nextBtn);
  return nav;
}

let activeRespMenu = null;
function closeRespMenus() {
  if (activeRespMenu) {
    activeRespMenu.menu.remove();
    activeRespMenu.anchor?.setAttribute("aria-expanded", "false");
    activeRespMenu = null;
  }
}

function openResponseMoreMenu(anchor, { messageId, content, createdAt, versionId }) {
  const same = activeRespMenu && activeRespMenu.anchor === anchor;
  closeFloatingMenus();
  closeRespMenus();
  if (same) return;

  const menu = document.createElement("div");
  menu.className = "resp-more-menu";
  menu.setAttribute("role", "menu");
  menu.setAttribute("aria-label", "Response options");

  const ts = document.createElement("div");
  ts.className = "resp-menu-ts";
  ts.textContent = formatMessageTimestamp(createdAt);

  const makeRow = (iconPaths, label, onClick) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "resp-menu-item";
    btn.setAttribute("role", "menuitem");
    btn.append(makeSvgIcon(iconPaths, "0 0 24 24", 18), document.createTextNode(label));
    btn.addEventListener("click", () => {
      closeRespMenus();
      onClick();
    });
    return btn;
  };

  const branchItem = makeRow(ICONS.branch, "Branch in new chat", async () => {
    if (state.busy || messageId == null || !state.selected) return;
    try {
      const branched = await api(`/api/chats/${state.selected}/branch`, json("POST", { message_id: messageId }));
      await refresh();
      state.selected = branched.id;
      showChat(branched);
      renderHistory();
      status("Branched in new chat.");
    } catch (e) {
      status(e.message || "Couldn't branch conversation.", true);
    }
  });
  const sourceItem = makeRow(ICONS.folderAdd, "Add to project sources", () => {
    openProjectSourceDialog({ content, messageId, versionId });
  });

  menu.append(ts, branchItem, sourceItem);
  document.body.append(menu);

  const rect = anchor.getBoundingClientRect();
  const left = Math.min(Math.max(8, rect.left), window.innerWidth - 248);
  const top = rect.bottom + 180 > window.innerHeight ? Math.max(8, rect.top - 176) : rect.bottom + 6;
  menu.style.left = left + "px";
  menu.style.top = top + "px";
  anchor.setAttribute("aria-expanded", "true");
  activeRespMenu = { menu, anchor };

  const items = [branchItem, sourceItem];
  items[0].focus();
  menu.addEventListener("keydown", e => {
    const idx = items.indexOf(document.activeElement);
    if (e.key === "ArrowDown") { e.preventDefault(); items[(idx + 1) % items.length].focus(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); items[(idx - 1 + items.length) % items.length].focus(); }
    else if (e.key === "Escape") { e.preventDefault(); closeRespMenus(); anchor.focus(); }
  });
}

function openFeedbackMenu(anchor, messageId, onSaved, source_version_id) {
  const chatId = state.selected;
  closeRespMenus();
  const menu = document.createElement("div");
  menu.className = "feedback-menu";
  menu.setAttribute("role", "dialog");
  menu.setAttribute("aria-label", "Feedback details");
  const title = document.createElement("div");
  title.className = "feedback-menu-title";
  title.textContent = "What went wrong?";
  menu.append(title);
  ["Incorrect information", "Did not follow instructions", "Missing information", "Poor formatting", "Incomplete response", "Other"].forEach(cat => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "feedback-cat-btn";
    b.textContent = cat;
    b.onclick = async () => {
      closeRespMenus();
      try {
        await api(`/api/chats/${chatId}/messages/${messageId}/feedback`, json("POST", {rating:"down", category:cat, source_version_id}));
      } catch (e) { status(e.message, true); return; }
      onSaved?.();
      status("Feedback recorded.");
    };
    menu.append(b);
  });
  menu.append(makeActionBtn("Add correction", "Review a correction", async () => {
    closeRespMenus();
    const comment = window.prompt("Write the corrected answer or a reusable instruction (up to 1,000 characters).")?.trim();
    if (!comment) return;
    if (comment.length > 1000) { status("Shorten the correction to 1,000 characters.", true); return; }
    try {
      await api(`/api/chats/${chatId}/messages/${messageId}/feedback`, json("POST", {rating:"down", category:"Reviewed correction", comment, source_version_id}));
      status("Correction saved with this response.");
      if (!$("pref-memory")?.checked || state.temporaryChat) return;
      const chat = await api("/api/chats/" + encodeURIComponent(chatId));
      const scope = chat.project_id ? "this project" : "personal chats";
      if (!(await showConfirmDialog({ title: "Reuse instruction?", message: `Also reuse this instruction in ${scope}?\n\n${comment}`, confirmLabel: "Save instruction" }))) return;
      await api("/api/memories", json("POST", {category:"instruction", project_id:chat.project_id || null, content:comment}));
      status("Instruction saved. Manage it in Saved memories.");
    } catch (e) { status(e.message, true); }
  }, "feedback-cat-btn"));
  document.body.append(menu);
  const rect = anchor.getBoundingClientRect();
  menu.style.left = Math.min(Math.max(8, rect.left), window.innerWidth - 268) + "px";
  menu.style.top = (rect.bottom + 240 > window.innerHeight ? Math.max(8, rect.top - 235) : rect.bottom + 6) + "px";
  activeRespMenu = { menu, anchor };
}

function stripWritingArtifactFences(source) {
  const lines = String(source || "").replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let inWriting = false;
  let fenceChar = "";
  let fenceLen = 0;
  let depth = 0;
  for (const line of lines) {
    if (!inWriting) {
      const m = line.match(/^\s*(`{3,}|~{3,})\s*(writing|thinkframe-writing|prompt)\s*$/i);
      if (m) {
        inWriting = true;
        fenceChar = m[1][0];
        fenceLen = m[1].length;
        depth = 1;
        continue;
      }
      out.push(line);
    } else {
      const nestedOpen = new RegExp(`^\\s*${fenceChar}{3,}\\s*[a-zA-Z0-9_+-]+\\s*$`);
      const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
      if (nestedOpen.test(line)) {
        depth++;
        out.push(line);
      } else if (closeRe.test(line)) {
        depth--;
        if (depth === 0) {
          inWriting = false;
          fenceChar = "";
          fenceLen = 0;
        } else {
          out.push(line);
        }
      } else {
        out.push(line);
      }
    }
  }
  return out.join("\n").trim();
}

let activeSpeech = null;

function stopPlayback() {
  const session = activeSpeech;
  if (!session) return;
  activeSpeech = null;
  session.controller.abort();
  if (session.native) window.speechSynthesis?.cancel();
  if (session.audio) {
    session.audio.pause();
    session.audio.removeAttribute("src");
  }
  if (session.url) URL.revokeObjectURL(session.url);
  session.pause.remove();
  session.button.classList.remove("is-active");
  session.button.replaceChildren(makeSvgIcon(ICONS.speaker, "0 0 24 24", 18));
  session.button.title = "Read aloud";
  session.button.setAttribute("aria-label", "Read aloud");
}

function playResponse(button, text) {
  const same = activeSpeech?.button === button;
  stopPlayback();
  if (same) return;
  if (!text) { status("No spoken text in this response."); return; }
  const pause = document.createElement("button");
  pause.className = "action-btn";
  pause.type = "button";
  pause.textContent = "Pause";
  pause.disabled = true;
  const session = {button, pause, controller:new AbortController(), paused:false};
  activeSpeech = session;
  button.classList.add("is-active");
  button.replaceChildren(makeSvgIcon(ICONS.stop, "0 0 24 24", 18));
  button.title = "Stop reading";
  button.setAttribute("aria-label", button.title);
  button.after(pause);
  const fail = () => {
    if (activeSpeech !== session) return;
    stopPlayback();
    status("Local speech playback is unavailable.", true);
  };
  pause.onclick = async () => {
    if (activeSpeech !== session) return;
    try {
      const player = session.native ? window.speechSynthesis : session.audio;
      if (!session.paused) player.pause();
      else if (session.native) player.resume();
      else await player.play();
      session.paused = !session.paused;
      pause.textContent = session.paused ? "Resume" : "Pause";
    } catch { fail(); }
  };
  let rest = text;
  async function next() {
    if (activeSpeech !== session) return;
    if (session.url) URL.revokeObjectURL(session.url);
    session.url = session.audio = null;
    if (!rest || !button.isConnected) { stopPlayback(); return; }
    pause.disabled = true;
    const split = rest.length <= 600 ? rest.length : Math.max(rest.lastIndexOf(" ", 600), 0) || 600;
    const part = rest.slice(0, split);
    rest = rest.slice(split).trimStart();
    const lang = /[\u0B80-\u0BFF]/.test(part) ? "ta" : "en";
    const voice = window.speechSynthesis?.getVoices().find(v => v.localService && v.lang.startsWith(lang));
    session.native = Boolean(voice && window.SpeechSynthesisUtterance);
    try {
      if (session.native) {
        const utterance = new SpeechSynthesisUtterance(part);
        utterance.voice = voice;
        utterance.lang = voice.lang;
        utterance.onend = next;
        utterance.onerror = fail;
        pause.disabled = false;
        window.speechSynthesis.speak(utterance);
      } else {
        const resp = await fetch("/api/voice/tts", json("POST", {text:part, rate:0}, session.controller.signal));
        if (!resp.ok) throw Error();
        const blob = await resp.blob();
        if (activeSpeech !== session) return;
        session.url = URL.createObjectURL(blob);
        session.audio = new Audio(session.url);
        session.audio.onended = next;
        session.audio.onerror = fail;
        await session.audio.play();
        pause.disabled = false;
      }
    } catch { fail(); }
  }
  void next();
}

function attachAssistantToolbar(entry, content, { source = null, canContinue = false, stats = null, incompleteNote = "", messageId = null, versions = null, selectedVersion = 0, createdAt = "" } = {}) {
  entry.actions.replaceChildren();
  entry.article._responseSource = content;
  const sourceText = () => stripWritingArtifactFences(String(entry.article._responseSource || ""));
  entry.article.querySelector(".msg-incomplete-note")?.remove();
  entry.article.querySelector(".msg-inline-error")?.remove();
  if (incompleteNote) {
    const note = document.createElement("div");
    note.className = "msg-incomplete-note";
    note.textContent = incompleteNote;
    entry.article.insertBefore(note, entry.actions);
  }

  const nav = buildVersionNav(versions, selectedVersion, messageId, "Response versions");
  if (nav) entry.actions.append(nav);

  if (canContinue && source?.id && String(content || "").trim()) {
    entry.actions.append(makeActionBtn("Continue response", "Continue generating", () => {
      if (!entry.article.isConnected) return;
      runGeneration(null, { mode: "continue", targetMessageId: source.id, source });
    }, "action-btn retry retry-emphasis"));
  }

  // 1. Copy (strip outer writing artifact wrapper delimiters while preserving nested code fences)
  const copyBtn = makeIconActionBtn(ICONS.copy, "Copy", async () => {
    const cleanCopy = sourceText();
    if (!await copyText(cleanCopy)) return;
    copyBtn.replaceChildren(makeSvgIcon(ICONS.check, "0 0 24 24", 18));
    copyBtn.title = "Copied!";
    setTimeout(() => {
      copyBtn.replaceChildren(makeSvgIcon(ICONS.copy, "0 0 24 24", 18));
      copyBtn.title = "Copy";
    }, 1500);
  });

  // 2. Thumbs up & 3. Thumbs down
  const feedbackChat = state.selected;
  const feedbackRevision = versions?.[selectedVersion]?.version_id;
  const currentFeedback = stats?.feedback?.rating || null;
  let activeRating = currentFeedback;
  const rate = async rating => {
    if (!state.selected || feedbackChat !== state.selected || !upBtn.isConnected || messageId == null || upBtn.disabled) return;
    const next = activeRating === rating ? null : rating;
    upBtn.disabled = downBtn.disabled = true;
    try {
      await api(`/api/chats/${state.selected}/messages/${messageId}/feedback`, json("POST", {rating:next, source_version_id:feedbackRevision}));
      activeRating = next;
      upBtn.classList.toggle("is-active", next === "up");
      downBtn.classList.toggle("is-active", next === "down");
      if (next === "down" && downBtn.isConnected) openFeedbackMenu(downBtn, messageId, null, feedbackRevision);
    } catch (e) { status(e.message, true); }
    finally { upBtn.disabled = downBtn.disabled = false; }
  };
  const upBtn = makeIconActionBtn(ICONS.thumbUp, "Good response", () => rate("up"));
  const downBtn = makeIconActionBtn(ICONS.thumbDown, "Bad response", () => rate("down"));
  upBtn.classList.toggle("is-active", activeRating === "up");
  downBtn.classList.toggle("is-active", activeRating === "down");

  // 4. Read aloud (browser SpeechSynthesis with local Windows SAPI WAV fallback)
  const speakBtn = makeIconActionBtn(ICONS.speaker, "Read aloud", async () => {
    const clean = sourceText().replace(/```[\s\S]*?```/g, "code block").replace(/https?:\/\/\S+/g, "").replace(/[#*_`>\[\]]/g, " ").trim();
    playResponse(speakBtn, clean);
  });
  entry.article._readAloud = () => speakBtn.click();

  // 5. Share
  const shareBtn = makeIconActionBtn(ICONS.share, "Share", () => {
    openShareDialog(sourceText());
  });

  // 6. More options (...)
  const verObj = Array.isArray(versions) && versions[selectedVersion] ? versions[selectedVersion] : null;
  const moreBtn = makeIconActionBtn(ICONS.dots, "More options", e => {
    e.stopPropagation();
    openResponseMoreMenu(moreBtn, {
      messageId,
      content,
      createdAt: verObj?.created_at || createdAt,
      versionId: verObj?.version_id || "",
    });
  });
  moreBtn.setAttribute("aria-haspopup", "menu");
  moreBtn.setAttribute("aria-expanded", "false");

  entry.actions.append(copyBtn);
  if (messageId != null) entry.actions.append(upBtn, downBtn);
  entry.actions.append(speakBtn);
  if (messageId != null) {
    entry.actions.append(makeIconActionBtn(ICONS.retry, "Regenerate", () =>
      runGeneration(null, { mode: "retry", targetMessageId: messageId, source })));
  }
  entry.actions.append(shareBtn, moreBtn);
}

let activeInlineEditor = null;
function cancelActiveInlineEdit() {
  if (activeInlineEditor) {
    activeInlineEditor.cancel();
    activeInlineEditor = null;
  }
}

function beginInlineUserEdit(entry, message) {
  if (state.busy || !state.selected || !message?.id) return;
  cancelActiveInlineEdit();
  const origText = displayImageMessage(message.content, false);
  const textEl = entry.text;
  const actionsEl = entry.actions;
  textEl.hidden = true;
  actionsEl.hidden = true;

  const box = document.createElement("div");
  box.className = "inline-edit-box";
  const ta = document.createElement("textarea");
  ta.className = "inline-edit-textarea";
  ta.value = origText;
  ta.setAttribute("aria-label", "Edit message");

  const btns = document.createElement("div");
  btns.className = "inline-edit-actions";
  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.className = "inline-cancel-btn";
  cancelBtn.textContent = "Cancel";
  const sendBtn = document.createElement("button");
  sendBtn.type = "button";
  sendBtn.className = "inline-send-btn";
  sendBtn.textContent = "Send";

  const resize = () => {
    ta.style.height = "auto";
    ta.style.height = Math.min(260, Math.max(44, ta.scrollHeight)) + "px";
    sendBtn.disabled = !ta.value.trim();
  };
  ta.addEventListener("input", resize);

  const restore = () => {
    box.remove();
    textEl.hidden = false;
    actionsEl.hidden = false;
    if (activeInlineEditor?.box === box) activeInlineEditor = null;
  };
  cancelBtn.onclick = restore;

  const submitEdit = async () => {
    const nextText = ta.value.trim();
    if (!nextText || state.busy) return;
    restore();
    await runInlineEditGeneration(message.id, nextText, message.versions?.[message.selected_version || 0]?.version_id);
  };
  sendBtn.onclick = submitEdit;

  ta.addEventListener("keydown", e => {
    if (e.key === "Escape") { e.preventDefault(); restore(); }
    else if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submitEdit(); }
  });

  btns.append(cancelBtn, sendBtn);
  box.append(ta, btns);
  entry.article.insertBefore(box, actionsEl);
  activeInlineEditor = { box, cancel: restore };
  resize();
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
}

async function runInlineEditGeneration(messageId, editedContent, sourceVersionId) {
  const editSelection = state.modelPreference;
  const editEffort = snapshotEffort();
  if (!editEffort) return;
  if (state.busy || !state.selected || !messageId) return;
  const chatId = state.selected;
  const controller = new AbortController();
  state.controller = controller;
  state.generatingChatId = chatId;
  setBusy(true);
  status("Updating conversation…");

  // Update edited user message visually and clear subsequent messages below it
  const userNode = messages.querySelector(`.message.user[data-message-id="${CSS.escape(String(messageId))}"]`);
  if (userNode) {
    const uText = userNode.querySelector(".message-text");
    if (uText) uText.textContent = editedContent;
    while (userNode.nextElementSibling) userNode.nextElementSibling.remove();
  }
  const answer = addMessage("assistant", "", { render: false, thinking: true });
  state.liveArticle = answer.article;
  let pending = "";
  let rafId = 0;
  const scheduleRender = () => {
    if (rafId) return;
    rafId = requestAnimationFrame(() => {
      rafId = 0;
      if (!answer.article.isConnected || !editGenerating) return;
      answer.text.classList.add("is-streaming");
      if (window.renderMarkdownIncremental) window.renderMarkdownIncremental(answer.text, pending, txt => copyText(txt));
      else answer.text.textContent = pending;
      handleAutoScroll();
    });
  };
  let editRequestId, editDeadline, stoppingEdit = false, editGenerating = false;
  state.cancelCurrentGeneration = () => {
    stoppingEdit = true;
    if (!editRequestId) {
      if (!editDeadline) editDeadline = setTimeout(() => controller.abort(), 3500);
      return;
    }
    fetch("/api/chat/cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ conversation_id: chatId, request_id: editRequestId }), keepalive: true }).catch(() => {});
    controller.abort();
  };

  try {
    const resp = await fetch(`/api/chats/${chatId}/messages/${messageId}/edit`, json("POST", {
      content: editedContent, source_version_id: sourceVersionId,
      ...effortPayload(editEffort, editSelection),
      temporary: Boolean(state.temporaryChat),
      custom_instructions: $("pref-instructions")?.value?.trim() || null,
      response_length: $("pref-length")?.value || "auto",
      language: $("pref-language")?.value || "auto",
      use_memory: $("pref-memory") ? Boolean($("pref-memory").checked) : true,
      use_web_search: $("pref-web-search") ? Boolean($("pref-web-search").checked) : true,
    }, controller.signal));
    if (!resp.ok) {
      const data = await resp.json().catch(() => ({}));
      throw new Error(rejectEffort(editSelection, data.detail?.code) || "Failed to edit message.");
    }
    let editStats;
    const completed = await readStream(
      resp,
      d => {
        if (stoppingEdit) return;
        if (d.trim()) {
          editGenerating = true;
          answer.thinking?.update({phase:"streaming"});
        }
        pending += d;
        scheduleRender();
      },
      (_, phase, event) => {
        if (!stoppingEdit && phase !== "generating" && phase !== "streaming") answer.thinking?.update({...event, phase});
      },
      value => { editStats = value; },
      () => { pending = ""; delete answer.text._tfBlockCache; },
      () => {},
      () => {},
      event => {
        if (event.request_id) {
          editRequestId = event.request_id;
          answer.thinking?.bindRequest(editRequestId);
          answer.article.dataset.generationId = editRequestId;
          setChatGenState(chatId, {requestId:editRequestId});
        }
        if (stoppingEdit) state.cancelCurrentGeneration?.();
      }
    );
    if (!completed) throw new Error("Edited response interrupted.");
    answer.thinking?.complete({ measured:editStats?.reasoning_measured, thoughtDurationS:editStats?.thought_duration_s, thinkingSummary:editStats?.thinking_summary });
  } catch (e) {
    answer.thinking?.fail(controller.signal.aborted ? "Response cancelled." : "Edit failed.", controller.signal.aborted ? "cancelled" : "error");
    if (!controller.signal.aborted) status(e.message || "Edit failed.", true);
  } finally {
    clearTimeout(editDeadline);
    answer.thinking?.destroy();
    if (rafId) cancelAnimationFrame(rafId);
    if (pending && answer.article.isConnected) window.renderMarkdownIncremental(answer.text, pending, txt => copyText(txt));
    answer?.text?.classList.remove("is-streaming");
    state.cancelCurrentGeneration = null;
    state.generatingChatId = null;
    if (state.controller === controller) state.controller = null;
    setBusy(false, chatId);
    const saved = await api(`/api/chats/${chatId}`).catch(() => null);
    if (saved && state.selected === chatId && !state.controller) showChat(saved, userScrolledUp);
    refresh().catch(() => {});
    status("");
  }
}

function renderGeneratedImage(entry, media, latest = false) {
  if (!media || !/^[a-f0-9]{32}$/.test(media.id) || media.chat_id !== state.selected) return;
  const existing = entry.article.querySelector(".generated-media");
  if (existing?.dataset.imageId === media.id) return;
  existing?.remove();
  const figure = document.createElement("figure");
  figure.className = "generated-media";
  figure.dataset.imageId = media.id;
  const img = new Image();
  img.alt = media.alt || "Generated image";
  img.src = "/api/images/file/" + media.id + ".png";
  if (media.width && media.height) { img.width = media.width; img.height = media.height; }
  const view = document.createElement("button");
  view.type = "button";
  view.title = "Open full-size image";
  view.append(img);
  view.onclick = () => openImageViewer(img.src, img.alt);
  const bar = document.createElement("figcaption");
  const action = (icon,label,handler) => bar.append(makeIconActionBtn(icon,label,handler));
  action(["M12 3v12m-5-5 5 5 5-5","M4 16v5h16v-5"],"Download image",() => {
    const link = document.createElement("a");
    link.href = img.src;
    link.download = "ThinkFrame-" + media.id + ".png";
    link.click();
  });
  if (navigator.clipboard?.write && window.ClipboardItem) action(ICONS.copy,"Copy image",async () => {
    try {
      const response = await fetch(img.src);
      if (!response.ok) throw new Error();
      await navigator.clipboard.write([new ClipboardItem({"image/png":await response.blob()})]);
      showToast("Image copied");
    } catch { showToast("Couldn’t copy the image. Use Download image instead."); }
  });
  if (latest) action(ICONS.edit,"Describe an edit",() => {
    if (!input.value.trim()) {
      input.value = "Edit this image: ";
      input.dispatchEvent(new Event("input"));
    }
    input.focus();
  });
  action(["M5 12h.1M12 12h.1M19 12h.1"],"Image details",() =>
    showToast(img.naturalWidth + " × " + img.naturalHeight + " · PNG"));
  img.onerror = () => {
    figure.replaceChildren(makeActionBtn("Image unavailable · Retry","Reload saved image",()=>{
      figure.remove();
      renderGeneratedImage(entry,media,latest);
    }));
  };
  figure.append(view,bar);
  entry.article.insertBefore(figure,entry.actions);
}

function showChat(chat, preserveScroll = false, interrupted = false, options = {}) {
  detachRecovery();
  stopPlayback();
  const prevTop = preserveScroll ? transcript.scrollTop : 0;
  closeFloatingMenus();
  closeRespMenus();
  const list = chat.messages || [];
  if (list.length && state.chats.find(c=>c.id === chat.id)?.title_pending) _pollAutoTitle(chat.id);
  const {liveAnswer, liveUser, liveText} = options;
  const reuse = liveAnswer?.article.isConnected && liveUser?.article.isConnected &&
    list.length === messages.querySelectorAll("article.message").length &&
    list.at(-1)?.role === "assistant" && list.at(-2)?.role === "user" &&
    list.at(-1).content === liveText && !list.at(-1).artifacts?.length;
  if (!reuse) messages.replaceChildren();
  $("welcome").hidden = Boolean(state.selected || list.length);
  syncWelcomeState();

  list.forEach((message, idx) => {
    const isLast = idx === list.length - 1;
    const statsKey = chat.id + ":" + (message.id || idx);
    const savedStats = {...(state.statsMap.get(statsKey) || {}), ...message.stats, ...message.metadata};
    const visibleContent = message.role === "user" ? displayImageMessage(message.content) : message.content;
    const savedAtts = Array.isArray(savedStats?.attachments) ? savedStats.attachments : [];
    if (reuse && idx < list.length - 2) return;
    const entry = reuse ? (isLast ? liveAnswer : liveUser) : addMessage(message.role, visibleContent, {
      render: true,
      messageId: message.id,
      attachments: message.role === "user" ? savedAtts : [],
    });
    if (reuse) {
      entry.article.dataset.messageId = String(message.id);
      entry.actions.replaceChildren();
    }
    if (message.role === "assistant" && options.liveGeneration && ["preparing","generating"].includes(message.generation_status)) {
      entry.article.dataset.generationId = message.generation_id;
      entry.actions.replaceChildren();
      return;
    }
    if (message.role === "user") {
      const uNav = buildVersionNav(message.versions, message.selected_version || 0, message.id, "Message versions");
      if (uNav) entry.actions.append(uNav);
      const copyBtn = makeIconActionBtn(ICONS.copy, "Copy", async () => {
        if (!await copyText(displayImageMessage(message.content, false))) return;
        copyBtn.replaceChildren(makeSvgIcon(ICONS.check, "0 0 24 24", 18));
        setTimeout(() => copyBtn.replaceChildren(makeSvgIcon(ICONS.copy, "0 0 24 24", 18)), 1400);
      });
      entry.actions.append(copyBtn);
      if (message.id) {
        entry.actions.append(makeIconActionBtn(ICONS.edit, "Edit message", () => beginInlineUserEdit(entry, message)));
      }
    } else if (message.role === "assistant") {
      if (Array.isArray(message.artifacts) && message.artifacts.length) {
        for (const artifact of message.artifacts) {
          entry.addArtifactCard(artifact);
        }
      }
      if (savedStats?.plugin_requirements && !savedStats?.plugin_package) {
        renderPluginRequirementsCard(entry, savedStats.plugin_requirements);
      }
      if (savedStats?.plugin_package) {
        renderPluginPackageCard(entry, savedStats.plugin_package);
      }
      if (savedStats?.skill_draft) {
        renderSkillDraftCard(entry, savedStats.skill_draft);
      }
      if (!reuse && !entry.article.querySelector(".thinking-panel")) {
        const hasThinkingHistory = Boolean(
          savedStats &&
          (Number(savedStats.thought_duration_s) > 0 ||
            Number(savedStats.thinking_ms) > 0 ||
            (Array.isArray(savedStats.thinking_summary) && savedStats.thinking_summary.length > 0))
        );
        if (hasThinkingHistory) {
          const histPanel = createThinkingPanel({
            completed: true,
            requestId: message.generation_id || savedStats.request_id,
            measured: savedStats.reasoning_measured,
            thoughtDurationS: savedStats.thought_duration_s,
            thinkingMs: savedStats.thinking_ms,
            thinkingSummary: savedStats.thinking_summary,
            think: savedStats.think
          });
          entry.article.insertBefore(histPanel.element, entry.text);
        }
      }
      if (message.generation_id) entry.article.dataset.generationId = message.generation_id;
      const effectiveStats = {
        ...(savedStats || {}),
        truncated: Boolean(savedStats?.truncated || message.generation_status === "truncated" || message.finish_reason === "length"),
        interrupted: Boolean(savedStats?.interrupted || message.generation_status === "interrupted"),
        cancelled: Boolean(savedStats?.cancelled || message.generation_status === "cancelled")
      };
      if (!message.content?.trim() && ["failed","interrupted","cancelled"].includes(message.generation_status)) {
        const note = document.createElement("div");
        note.className = "msg-incomplete-note response-failure";
        note.setAttribute("role","status");
        const reason = savedStats?.failure_code;
        note.textContent = message.generation_status === "cancelled" ? "Generation stopped."
          : reason === "model_initialization_failed" ? "This response could not start. Please try again shortly."
          : reason === "image_failed" ? "Image creation failed. Check available memory and try again."
          : reason === "invalid_json" || reason === "format_mismatch"
          ? "The answer didn’t match the requested format. Try generating it again."
          : reason === "stalled" || reason === "timeout"
          ? "Generation timed out before an answer could be saved."
          : "Generation stopped before an answer was saved.";
        entry.article.querySelector(".msg-incomplete-note")?.remove();
        entry.article.insertBefore(note, entry.actions);
        entry.actions.replaceChildren(makeActionBtn("Retry response", "Retry this response", () =>
          runGeneration(null, {mode:"retry", targetMessageId:message.id, source:message}), "action-btn retry"));
        const versions = buildVersionNav(message.versions, message.selected_version || 0, message.id, "Response versions");
        if (versions) entry.actions.prepend(versions);
        return;
      }
      const isStillGenerating = Boolean(options.liveGeneration || message.generation_status === "generating");
      const incompleteInfo = isStillGenerating ? null : describeIncompleteStats(effectiveStats, message.continuation_available);
      const interruptedFallback = isLast && interrupted && message.continuation_available == null;
      renderGeneratedImage(entry, message.metadata?.generated_image, isLast);
      const incomplete = Boolean(!isStillGenerating && (incompleteInfo?.isIncomplete || (interruptedFallback && !effectiveStats?.cancelled)));
      const canContinue = Boolean(!isStillGenerating && (message.continuation_available ?? (incompleteInfo?.canContinue || interruptedFallback)));
      attachAssistantToolbar(entry, message.content, {
        source: message,
        canContinue,
        stats: effectiveStats,
        incompleteNote: incomplete ? (incompleteInfo?.label || "Response was interrupted before finishing.") : "",
        messageId: message.id,
        versions: message.versions,
        selectedVersion: message.selected_version || 0,
        createdAt: message.created_at || ""
      });
    }
  });

  if (!options.liveGeneration && list.length && list[list.length - 1].role !== "assistant") {
    const retryWrap = document.createElement("div");
    retryWrap.className = "msg-actions";
    const pendingUser = list.at(-1);
    const note = document.createElement("span");
    note.className = "response-failure";
    note.textContent = "The response didn’t finish. You can retry this message.";
    retryWrap.append(note,makeActionBtn("Retry response", "Retry response generation", () =>
      runGeneration(null, {mode:"retry", pendingUser}), "action-btn retry retry-emphasis"));
    messages.append(retryWrap);
  }

  if (preserveScroll && userScrolledUp) {
    transcript.scrollTop = prevTop;
    lastTranscriptTop = transcript.scrollTop;
    updateJumpButton();
  } else {
    scrollToBottom();
  }
  updateControls();
}

let restoreTimer = 0;
const chatBoot = phase => {
  clearTimeout(restoreTimer);
  document.documentElement.dataset.chatBoot = phase;
  const loading = phase==="loading" || phase==="offline";
  transcript.setAttribute("aria-busy",String(loading));
  document.querySelector(".composer-region").inert = loading;
  if (loading) {
    $("welcome").hidden = true;
    syncWelcomeState();
  }
};
function retryChatLoad() {
  const id=getChatIdFromUrl();
  if (id && document.documentElement.dataset.chatBoot==="offline")
    void selectChat(id,{skipPush:true});
}
$("retry-chat-load").onclick=retryChatLoad;
window.addEventListener("online",retryChatLoad);

function rememberChatView() {
  if (!state.selected || state.temporaryChat || state.selected !== getChatIdFromUrl()) return;
  try {
    const rect=transcript.getBoundingClientRect();
    const anchor=Array.from(messages.querySelectorAll("article[data-message-id]"))
      .find(el=>el.getBoundingClientRect().bottom>rect.top);
    const left=Array.from(messages.querySelectorAll(".code-body,.table-scroll"),el=>el.scrollLeft);
    const replay=replayCheckpoint?.chatId===state.selected ? replayCheckpoint : null;
    sessionStorage.setItem("tfa:resume:" + state.selected, JSON.stringify({
      anchor:anchor?.dataset.messageId, offset:anchor?.getBoundingClientRect().top-rect.top, left,
      sidebar:$("sidebar").classList.contains("open"),
      resources:state.attachedResources.map(({id,provider,title})=>({id,provider,title})),
      draft: input.value, top: transcript.scrollTop, follow: getMaxScrollTop() - transcript.scrollTop < 48
    }));
    const extraKey="tfa:pending:"+state.selected;
    sessionStorage.removeItem(extraKey);
    if (attachment || replay) sessionStorage.setItem(extraKey,JSON.stringify({attachment,replay}));
  } catch {}
}
window.addEventListener("pagehide", rememberChatView);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) rememberChatView();
  else void syncBackendGenerationState();
});
window.addEventListener("online", () => void syncBackendGenerationState());

function saveCurrentDraft() {
  if (state.temporaryChat) return;
  const key = state.selected || "__new__";
  rememberChatView();
  if (input.value) state.drafts.set(key, input.value);
  else state.drafts.delete(key);
}

function restoreDraft(chatId) {
  const key = chatId || "__new__";
  input.value = state.drafts.get(key) || "";
  resizeInput();
}

function getChatIdFromUrl() {
  const m = String(window.location.pathname || "").match(/^\/c\/([^/]+)\/?$/);
  if (!m) return null;
  try {return decodeURIComponent(m[1]);} catch {return m[1];}
}

function updateUrlForChat(id, replace = false) {
  const target = id ? `/c/${encodeURIComponent(id)}` : "/";
  if (window.location.pathname === target) return;
  try {
    if (replace) window.history.replaceState({ chatId: id || null }, "", target);
    else window.history.pushState({ chatId: id || null }, "", target);
  } catch {}
}

async function selectChat(id, opts = {}) {
  const { skipPush = false, replaceUrl = false } = opts;
  closePluginsPage({ skipPush: true });
  saveCurrentDraft();
  cancelAudioSession();
  state.activeLoadController?.abort();
  const loadId = ++state.loadId;
  const restoring=getChatIdFromUrl()===id && (skipPush || document.documentElement.dataset.chatBoot==="offline");
  if (restoring || !state.selected) chatBoot("loading");
  const load = new AbortController();
  state.activeLoadController = load;
  const deadline=setTimeout(()=>load.abort(),20000);
  try {
    let chat = null;
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        chat = await api("/api/chats/" + encodeURIComponent(id),{signal:load.signal,cache:"no-store"});
        break;
      } catch (err) {
        if (loadId !== state.loadId || load.signal.aborted) throw err;
        const st = err?.httpStatus || err?.status;
        if (st && [401, 403, 404].includes(st)) throw err;
        if (attempt < 2) {
          await new Promise(r => setTimeout(r, 400 * (attempt + 1)));
          continue;
        }
        throw err;
      }
    }
    if (loadId!==state.loadId || (restoring && getChatIdFromUrl()!==id)) return;
    if (!Array.isArray(chat.messages) || String(chat.id)!==String(id)) throw Error("Conversation unavailable.");
    const live = chat.messages?.at(-1)?.role==="user" ?
      await api("/api/generation-state?conversation_id=" + encodeURIComponent(id)).catch(()=>null) : null;
    if (loadId !== state.loadId || (restoring && getChatIdFromUrl()!==id)) return;
    resetTemporaryChat();
    state.selected = id;
    state.fork = null;
    clearAttachment();
    state.attachedResources = [];
    renderResourceChips();
    let resumeView = null;
    try {
      resumeView = JSON.parse(sessionStorage.getItem("tfa:resume:" + id));
      const extra=JSON.parse(sessionStorage.getItem("tfa:pending:"+id));
      if (extra?.replay?.chatId===id) replayCheckpoint=extra.replay;
      if (extra?.attachment?.name) {attachment=extra.attachment;renderTFMAttachment();}
      if (Array.isArray(resumeView?.resources)) resumeView.resources.forEach(addAttachedResource);
    } catch {}
    if (!state.drafts.has(id) && typeof resumeView?.draft === "string") state.drafts.set(id,resumeView.draft);
    restoreDraft(id);
    if (!skipPush) updateUrlForChat(id, replaceUrl);
    renderHistory();
    document.title=chat.title ? chat.title+" · ThinkFrame AI" : "ThinkFrame AI";
    chatBoot("restored");
    showChat(chat,false,false,{liveGeneration:live?.chat_id===id && !!live.request_id});
    if (resumeView) {
      const position = () => {
        if (loadId !== state.loadId || state.selected !== id) return;
        messages.querySelectorAll(".code-body,.table-scroll").forEach((node,i)=>{
          if (resumeView.left?.[i]) node.scrollLeft=resumeView.left[i];
        });
        if (!resumeView.follow && Number.isFinite(resumeView.top)) {
          const anchor=resumeView.anchor && messages.querySelector('article[data-message-id="'+CSS.escape(resumeView.anchor)+'"]');
          transcript.scrollTop=anchor && Number.isFinite(resumeView.offset)
            ? transcript.scrollTop + anchor.getBoundingClientRect().top-transcript.getBoundingClientRect().top-resumeView.offset : resumeView.top;
          lastTranscriptTop=transcript.scrollTop;
          userScrolledUp=getMaxScrollTop()-transcript.scrollTop>48;
        }
        updateJumpButton();
      };
      position();
      requestAnimationFrame(position);
    }
    void syncBackendGenerationState();
    status("");
    if (window.matchMedia("(max-width: 900px)").matches) setSidebar(Boolean(restoring && resumeView?.sidebar));
  } catch (error) {
    if (loadId !== state.loadId) return;
    if (error?.name === "AbortError" && state.activeLoadController !== load) return;
    const is404 = error?.httpStatus === 404 || error?.status === 404;
    if (is404 || [401,403].includes(error?.httpStatus || error?.status)) {
      try {
        sessionStorage.removeItem("tfa:resume:"+id);
        sessionStorage.removeItem("tfa:pending:"+id);
      } catch {}
      state.drafts.delete(id);
      if (state.chats.some(c => c.id === id)) {
        state.chats = state.chats.filter(c => c.id !== id);
        renderHistory();
      }
      void refresh({ force: true });
      updateUrlForChat(null, true);
      newChat(true, { skipPush: true, replaceUrl: true });
      if (!restoring) status("Conversation not found.", true);
      return;
    }
    if (restoring && getChatIdFromUrl()===id) {
      chatBoot("offline");
      const retries=opts.retries||0;
      restoreTimer=setTimeout(()=>{
        if (loadId===state.loadId && getChatIdFromUrl()===id) void selectChat(id,{...opts,retries:retries+1});
      },Math.min(30000,1000*2**Math.min(retries,5)));
      status("Unable to reach this conversation. Reconnecting…",true);
      return;
    }
    status(error.message, true);
  } finally {
    clearTimeout(deadline);
    if (state.activeLoadController === load) state.activeLoadController = null;
  }
}

function newChat(force = false, opts = {}) {
  chatBoot("empty");
  document.title="ThinkFrame AI";
  detachRecovery();
  cancelAudioSession();
  const { skipPush = false, replaceUrl = false } = opts;
  closePluginsPage({ skipPush: true });
  saveCurrentDraft();
  resetTemporaryChat();
  state.loadId++;
  state.selected = null;
  state.fork = null;
  state.pendingNewChatGen = null;
  state.generationPhase = "";
  state.generationState = "idle";
  state.activeRequestId = null;
  if (!state.chatGenerations.size) state.busy = false;
  if (!skipPush) updateUrlForChat(null, replaceUrl);
  clearAttachment();
  state.attachedResources = [];
  state.activePluginPackage = null;
  clearComposerCapability();
  renderResourceChips();
  messages.replaceChildren();
  userScrolledUp = false;
  updateJumpButton();
  $("welcome").hidden = false;
  syncWelcomeState();
  input.value = "";
  resizeInput();
  status("");
  restoreDraft(null);
  renderHistory();
  status("");
  updateControls();
  if (window.matchMedia("(max-width: 900px)").matches) setSidebar(false);
  input.focus({ preventScroll: true });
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
    if (!target || !target.isConnected) target = $("more-header-btn");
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
  activeNote.hidden = !(Boolean(getChatGenState(chat.id)));
  activeNote.textContent = Boolean(getChatGenState(chat.id))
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
    } else if (preview.active_job_id || (Boolean(getChatGenState(chat.id)))) {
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
    const running = getChatGenState(chat.id);
    if (running) {
      if (state.generatingChatId === chat.id) {
        state.cancelReason = "deleted";
        state.cancelCurrentGeneration?.();
      } else {
        await api("/api/chat/cancel", json("POST", {conversation_id: chat.id, request_id: running.requestId}));
      }
      const deadline = Date.now() + 5000;
      while (true) {
        const live = await api("/api/generation-state?conversation_id=" + encodeURIComponent(chat.id));
        if (!live.request_id && state.generatingChatId !== chat.id) break;
        if (Date.now() >= deadline) throw Error("The response is still stopping. Try deleting again shortly.");
        await new Promise(resolve => setTimeout(resolve, 150));
      }
    }

    const result = await api("/api/chats/" + chat.id, {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ delete_files: deleteFiles })
    });

    state.deletedChatIds.add(chat.id);
    state.drafts.delete(chat.id);
    try { sessionStorage.removeItem("tfa:resume:" + chat.id); } catch {}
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
    _saveChatsCache(state.chats, state.chatsNextCursor);
    if (wasSelected) newChat(true);
    else renderHistory();
    await refresh({ force: true }).catch(() => {});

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
  const hasModel = Boolean($("model").value) || state.chatModels.length > 0;
  const tunnelBlocked = window.workspaceFetch && (
    !state.online ||
    !state.chatModels.length ||
    state.modelLoading ||
    ["tunnel_offline", "auth_failed", "misconfigured"].includes(state.tunnelStatus)
  );
  const activeGen = getSelectedGenState();
  const isGenerating = Boolean(activeGen && (activeGen.state === "preparing" || activeGen.state === "generating" || activeGen.state === "cancelling"));
  const isCancelling = Boolean(activeGen && activeGen.state === "cancelling");
  const unavailable = isGenerating || state.busy || !state.online || !hasModel || Boolean(tunnelBlocked);
  const emptyPrompt = !input.value.trim() && !attachment && !state.attachedResources?.length;

  $("send").disabled = unavailable || emptyPrompt || attachmentReading;
  $("attach").disabled = isGenerating;
  $("remove-file").disabled = isGenerating;
  $("model").disabled = isGenerating || !state.online || !state.chatModels.length || Boolean(tunnelBlocked);
  const refreshBtn = $("refresh-models");
  if (refreshBtn) refreshBtn.disabled = isGenerating || state.modelLoading || !state.online;
  $("new-chat").disabled = false;
  // Stop button only visible when the CURRENTLY selected conversation is actively generating
  $("stop").hidden = !isGenerating;
  $("stop").disabled = isCancelling;
  // Send button visible when not generating
  const showVoice = Boolean(state.voiceAvailable && emptyPrompt && !isGenerating && !attachmentReading);
  $("voice-entry").hidden = !showVoice;
  $("voice-entry").disabled = unavailable || Boolean(state.voicePending);
  $("mic-btn").disabled = isGenerating || Boolean(state.voicePending);
  $("send").hidden = isGenerating || emptyPrompt;
  syncModelPill();
  document.querySelectorAll("[data-prompt], .message.user .action-btn").forEach(el => {
    el.disabled = isGenerating;
  });
  document.querySelectorAll(".retry").forEach(el => {
    // Retry buttons hidden during active generation, disabled otherwise
    if (isGenerating) {
      el.hidden = true;
    } else {
      el.hidden = false;
      el.disabled = unavailable;
    }
  });
}

function setBusy(value, chatId = state.selected, requestId = null) {
  state.busy = value;
  if (!value) {
    state.generationPhase = "";
    state.generationState = "idle";
    state.activeRequestId = null;
    clearChatGenState(chatId, requestId);
    if (!state.selected) state.pendingNewChatGen = null;
  } else {
    if (state.generationState === "idle") state.generationState = "preparing";
    setChatGenState(chatId, {
      state: state.generationState,
      requestId: requestId || state.activeRequestId || null,
      phase: state.generationPhase || "connecting"
    });
  }
  syncIndicators();
  updateControls();
}

// Sync frontend generation state with backend for the currently selected conversation only
let recovery = null;
let replayCheckpoint = null;
let checkingGeneration = false;

function detachRecovery() {
  recovery?.abort();
  recovery = null;
}

async function followReply(chatId, requestId, targetId) {
  const controller = new AbortController();
  recovery = controller;
  const current = () => {
    const active = getChatGenState(chatId);
    return recovery === controller && state.selected === chatId && !controller.signal.aborted &&
      active?.requestId === requestId && active.state !== "cancelling";
  };
  let waiting, frame = 0;
  try {
    const resume = replayCheckpoint?.requestId === requestId && replayCheckpoint.chatId === chatId &&
      replayCheckpoint.targetId === targetId ? replayCheckpoint : null;
    const url = "/api/chats/" + encodeURIComponent(chatId) + "/generation/" + encodeURIComponent(requestId)
      + (resume ? "?since=" + resume.revision + "&cursor=" + resume.cursor : "");
    const response = await (window.workspaceFetch || fetch)(url, {signal: controller.signal, cache: "no-store"});
    if (!current() || !response.ok) return;
    const last = messages.querySelector("article.message:last-of-type");
    let article = targetId != null
      ? messages.querySelector('.message.assistant[data-message-id="' + CSS.escape(String(targetId)) + '"]')
      : last?.classList.contains("assistant") && last.dataset.generationId === requestId ? last : null;
    if (targetId != null && !article) return;
    if (!article) {
      if (messages.lastElementChild?.classList.contains("msg-actions")) messages.lastElementChild.remove();
      article = addMessage("assistant", "", {render:false}).article;
    }
    article.dataset.generationId = requestId;
    const text = article.querySelector(".message-text");
    clearPreviousOutcome(article);
    article.querySelector(".response-wait, .thinking-panel")?.remove();
    waiting = createThinkingPanel({requestId});
    waiting.update({ phase: "reconnecting" });
    article.prepend(waiting.element);
    let content = resume?.content || "";
    const paint = () => {
      frame = 0;
      if (!current() || !article.isConnected || article.dataset.generationId !== requestId || !content.trim()) return;
      text.classList.add("is-streaming");
      window.renderMarkdownIncremental(text, content, txt => copyText(txt));
      handleAutoScroll();
    };
    if (content) paint();
    await readStream(response, (delta,event) => {
      if (!current()) return;
      content += delta;
      if (delta.trim()) waiting?.update({phase:"streaming"});
      if (Number.isInteger(event.cursor) && Number.isInteger(event.revision))
        replayCheckpoint = {chatId,requestId,targetId,content,cursor:event.cursor,revision:event.revision};
      if (!frame) frame = requestAnimationFrame(paint);
    }, (_, phase, event) => {
      if (current()) waiting?.update(event);
    }, null, () => { if (current()) {content = ""; replayCheckpoint = null;} }, null, null, null, {requestId,chatId,targetId});
    if (frame) {
      cancelAnimationFrame(frame);
      paint();
    }
  } catch {
    // The state poll reattaches to the same producer or reads its final checkpoint.
  } finally {
    cancelAnimationFrame(frame);
    waiting?.destroy();
    article?.querySelector(".message-text")?.classList.remove("is-streaming");
    if (recovery === controller) recovery = null;
  }
}

async function syncBackendGenerationState() {
  if (checkingGeneration || state.temporaryChat) return;
  const selected = state.selected;
  const owned = state.controller;
  if (owned && (!selected || selected !== state.generatingChatId || state.liveArticle?.isConnected)) return;
  checkingGeneration = true;
  try {
    const st = selected ? await api("/api/generation-state?conversation_id=" + encodeURIComponent(selected)) : {};
    if (owned !== state.controller || selected !== state.selected || state.temporaryChat) return;
    const active = st.request_id && st.chat_id && st.chat_id !== "temporary";
    if (replayCheckpoint && replayCheckpoint.requestId !== st.request_id) replayCheckpoint = null;
    if (owned) {
      if (active && st.chat_id === selected && !recovery && st.request_id === getChatGenState(selected)?.requestId &&
          getChatGenState(selected)?.state !== "cancelling") void followReply(selected, st.request_id, st.target_message_id);
      return;
    }
    let changed = false;
    for (const [id, entry] of state.chatGenerations) {
      if (id !== selected || !entry.remote || (active && id === st.chat_id && entry.requestId === st.request_id)) continue;
      if (id === selected) {
        const saved = await api("/api/chats/" + encodeURIComponent(id));
        if (state.controller || selected !== state.selected) return;
        showChat(saved, true);
      }
      clearChatGenState(id, entry.requestId);
      changed = true;
    }
    if (active) {
      const existing = getChatGenState(st.chat_id);
      const phase = st.state === "cancelled" || (existing?.requestId === st.request_id && existing.state === "cancelling") ? "cancelling" : st.state;
      if (existing?.requestId !== st.request_id || existing.state !== phase) {
        setChatGenState(st.chat_id, {state:phase, requestId:st.request_id, remote:true});
        changed = true;
      }
      if (st.chat_id === selected && !recovery && phase !== "cancelling" && existing?.state !== "cancelling") void followReply(selected, st.request_id, st.target_message_id);
    }
    const entry = getSelectedGenState();
    const wasBusy = state.busy;
    state.busy = Boolean(active);
    state.activeRequestId = entry?.requestId || null;
    state.generationState = entry?.state || "idle";
    if (changed || wasBusy !== state.busy) {
      renderHistory();
      syncIndicators();
      updateControls();
      if (!active) refresh().catch(() => {});
    }
  } catch {
    // Preserve partial content during a transient outage.
  } finally {
    checkingGeneration = false;
  }
}

// Periodically sync backend state. Poll less frequently during active generation
// since streaming events already provide state updates. Poll more aggressively
// when idle to detect new generations quickly.
let backendSyncTimer = null;
function startBackendStateSync() {
  if (backendSyncTimer) clearInterval(backendSyncTimer);
  backendSyncTimer = setInterval(() => syncBackendGenerationState(), state.busy ? 2000 : 1000);
}
function stopBackendStateSync() {
  if (backendSyncTimer) {
    clearInterval(backendSyncTimer);
    backendSyncTimer = null;
  }
}

function computeUnifiedStatus() {
  if (state.busy) {
    return { label: "", cls: "is-generating" };
  }
  if (!state.online) {
    if (state.tunnelStatus === "auth_failed") return { label: "Authentication failed", cls: "is-error" };
    return { label: "Unavailable", cls: "is-offline" };
  }
  if (state.engineStatus === "starting") return { label: "Initializing", cls: "is-loading" };
  if (state.engineStatus === "busy" || state.tunnelStatus === "busy") return { label: "Generating", cls: "is-busy" };
  if (state.engineStatus === "error") return { label: "Recovering", cls: "is-warning" };
  if (state.tunnelStatus === "tunnel_offline") return { label: "Unavailable", cls: "is-offline" };
  if (state.tunnelStatus === "auth_failed") return { label: "Authentication failed", cls: "is-error" };
  if (state.tunnelStatus === "misconfigured") return { label: "Configuration error", cls: "is-error" };
  if (state.tunnelStatus === "timeout" || state.tunnelStatus === "stream_interrupted") return { label: "Recovering", cls: "is-warning" };
  if (state.modelLoading) return { label: "Initializing", cls: "is-loading" };
  if (state.lastOutcome === "interrupted") return { label: "Recovering", cls: "is-warning" };
  if (state.registryError || !state.chatModels.length) return { label: "Models unavailable", cls: "is-offline" };
  return { label: "Ready", cls: "is-ready" };
}

function syncIndicators() {
  const { label, cls } = computeUnifiedStatus();
  const indicator = $("connection");
  const providerBtn = $("provider");
  const providerLabel = $("provider-label");
  const statusTitle = state.online
    ? `${label} — click for runtime details`
    : `${label} — click to inspect connection`;

  if (indicator) {
    indicator.className = "connection " + cls;
    indicator.title = statusTitle;
  }
  if (providerBtn) {
    providerBtn.className = "provider " + cls;
    providerBtn.title = statusTitle;
  }
  if (providerLabel) providerLabel.textContent = label;

  const prov = state.config?.provider || "llama.cpp CUDA";
  const backendText = state.execution === "direct"
    ? "Direct · " + prov
    : state.execution === "node" ? "Node · " + prov
    : state.execution === "worker"
      ? "Worker · " + prov
      : "Local · " + prov;

  if ($("conn-detail-status")) $("conn-detail-status").textContent = label;
  if ($("conn-detail-backend")) $("conn-detail-backend").textContent = backendText;
  if ($("conn-detail-model")) {
    const selected = state.modelPreference?.model;
    $("conn-detail-model").textContent = !selected ? "Choose model" : selected === "auto" ? "Auto" :
      formatModelName(selected) + (!state.chatModels.includes(selected) ? " (unavailable)" :
        state.loadedModels?.includes(selected) ? " (loaded)" : " (installed)");
  }
  if ($("conn-detail-embed")) {
    $("conn-detail-embed").textContent = state.embeddingModels.length
      ? "Ready (" + state.embeddingModels.map(formatModelName).join(", ") + ")"
      : "Not detected";
  }
  syncModelPill();
}

const efforts = ["instant", "low", "medium", "high", "extra_high"];
const effortNames = ["Instant", "Low", "Medium", "High", "Extra High"];
const preferenceKey = "tf-model-preference-v3";
// Canonical IDs are the approved GGUF basenames used by llama.cpp telemetry.
// The legacy table only decodes saved settings. Availability comes from /api/models.
const instantId = "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf";
const thinkingId = "Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf";
function modelForEffort(choice) {
  return choice === "auto" ? "auto" : choice === "instant" ? instantId :
    efforts.includes(choice) ? thinkingId : null;
}
function normalizeSelection(saved, aliases = {}) {
  const previous = efforts.indexOf(saved?.previous) > 0 ? saved.previous : "medium";
  const raw = String(saved?.model ?? saved?.model_id ?? saved?.choice ?? saved ?? "")
    .trim().toLowerCase().replace(/\s*·\s*/g, " ");
  const match = id => id.toLowerCase() === raw || aliases[id]?.some(name => name.toLowerCase() === raw);
  let choice;
  if (raw === "auto") {
    const level = efforts.includes(saved?.effort) ? saved.effort : "auto";
    return {model:"auto", choice:level, previous:efforts.indexOf(level) > 0 ? level : previous};
  }
  else if (/^qwen3-(?:4b-(?:instruct|thinking)-2507-q4_k_m|coder-30b-a3b-instruct-ud-q2_k_xl)\.gguf$/i.test(raw)) {
    choice = efforts.includes(saved?.effort) ? saved.effort : raw.includes("thinking") ? "extra_high" : "medium";
  }
  else if (match(instantId) || ["instant","instruct","ministral-instruct","tfa 1.1 instant"].includes(raw)) choice = "instant";
  else if (match(thinkingId) || ["thinking","reasoning","ministral-reasoning","tfa 1.1 thinking","tfa 1.1 reasoning","deep reasoning"].includes(raw)) {
    const level = saved?.effort ?? saved?.choice;
    choice = efforts.indexOf(level) > 0 ? level : raw === "deep reasoning" ? "high" : previous;
  } else if (efforts.includes(raw)) choice = raw;
  else return {choice:"invalid", model:null, previous};
  return {model:modelForEffort(choice), choice, previous:efforts.indexOf(choice) > 0 ? choice : previous};
}
function readModelPreference(storage = null, aliases = {}) {
  try {
    storage ??= window.localStorage;
    for (const key of [preferenceKey, "tf-model-preference-v2"]) {
      const raw = storage.getItem(key);
      if (raw != null) {
        try { return normalizeSelection(JSON.parse(raw), aliases); }
        catch { return normalizeSelection(raw, aliases); }
      }
    }
    const legacy = storage.getItem("tf-thinking-effort");
    const model = storage.getItem("ai-app-model") || storage.getItem("ai-app-mode");
    if (legacy != null && legacy !== "") {
      return normalizeSelection(["auto","instant","medium","high","extra_high"][legacy] ?? legacy, aliases);
    }
    return normalizeSelection(model || "auto", aliases);
  } catch { return normalizeSelection("invalid"); }
}
function persistSelection(pref) {
  if (!pref.model) return;
  try {
    localStorage.setItem(preferenceKey, JSON.stringify({model:pref.model, effort:pref.choice, previous:pref.previous}));
  } catch { status("This selection will last until refresh."); }
}
state.modelPreference = readModelPreference();
function selectionCapabilities(data) {
  const names = new Set(data.chat_models || data.models || []);
  const compatible = data.generation_contract === 2 && Array.isArray(data.efforts) &&
    (data.model_selection_contract == null || data.model_selection_contract === 1);
  const models = {};
  if (compatible) for (const key of efforts) {
    const id = modelForEffort(key);
    if (data.efforts.includes(key) && (names.has(id) || data.automatic_routing === true) &&
        (!data.effort_models || data.effort_models[key] === id)) models[key] = id;
  }
  return {compatible, models};
}
function selectionProblem(choice) {
  if (choice === "invalid") return "Unrecognized saved model. Choose a model to continue.";
  if (state.registryError) return state.registryError;
  if (state.contract !== undefined && !state.online) return "Connection lost. Your selection is saved. Reconnect to continue.";
  if (state.contract === undefined) return "";
  if (!state.chatModels.length) return "No approved chat models found. Refresh models in Settings.";
  if (choice === "auto") return "";
  if (!state.manualSelection) return "This backend cannot apply manual model choices. Update the backend or choose Auto.";
  if (!state.effortModels?.[choice] && !state.chatModels.includes(modelForEffort(choice))) return "Saved model missing or unverified. Refresh models or choose another model.";
  if (!state.efforts.includes(choice)) return "This backend does not support the selected effort. Choose a supported level.";
  return "";
}
const modelErrors = {
  invalid_model:"Unknown saved model. Choose an installed model.",
  model_effort_conflict:"The current model cannot apply this effort. Choose a supported level.",
  model_unavailable:"Selected model missing or unverified. Refresh models or choose another model.",
  model_initialization_failed:"Local resources are unavailable. Please retry shortly."
};
function clearModelWarning() {
  const text = $("toast-text")?.textContent;
  if (text && (text === state.modelWarning || Object.values(modelErrors).includes(text))) {
    $("toast-close")?.click();
    status("");
  }
  state.modelWarning = "";
}
// A legacy listener can list installed weights without being able to route them.
// Saving a preference is safe there. snapshotEffort still gates every request.
function canChooseEffort(choice) {
  if (choice === "auto") return true;
  return (state.effortModels?.[choice] || state.chatModels.includes(modelForEffort(choice))) &&
    (!state.manualSelection || state.efforts.includes(choice));
}
let effortDrag = null;
let previousSelection = null;
let effortNotice = "";
function effortLimitation(choice) {
  const model = state.modelPreference.model;
  if (!model) return "Choose a model before adjusting effort.";
  if (!state.manualSelection) return "Manual effort is unavailable on this backend.";
  if (model === instantId && choice !== "instant") return "Instant supports only Instant effort.";
  if (model === thinkingId && choice === "instant") return "Thinking supports Low through Extra High.";
  if (!state.effortModels?.[choice]) return "This effort is unavailable with the current runtime.";
  return "";
}
function commitSliderEffort(choice) {
  effortNotice = effortLimitation(choice);
  if (!effortNotice) {
    const current = state.modelPreference;
    if (current.choice !== choice) {
      previousSelection = selectionProblem(current.choice) ? null : current;
      state.modelPreference = {...current, choice, previous:choice === "instant" ? current.previous : choice};
      state.preferenceMigrated = true;
      persistSelection(state.modelPreference);
    }
    clearModelWarning();
  }
  syncModelPill();
}
function selectEffort(choice) {
  effortNotice = "";
  if (!canChooseEffort(choice)) {
    const problem = selectionProblem(choice) || "This effort is unavailable.";
    state.modelWarning = problem;
    status(problem, true);
    syncModelPill();
    return;
  }
  clearModelWarning();
  if ((choice !== state.modelPreference.choice || modelForEffort(choice) !== state.modelPreference.model) && !selectionProblem(state.modelPreference.choice)) {
    previousSelection = state.modelPreference;
  }
  state.modelPreference = normalizeSelection({choice, previous:state.modelPreference.previous});
  state.preferenceMigrated = true;
  persistSelection(state.modelPreference);
  syncModelPill();
}
function rejectEffort(submitted, code) {
  if (!Object.hasOwn(modelErrors, code)) return null;
  let reason = code === "model_unavailable" && submitted?.model === "auto" && submitted.choice !== "auto"
    ? "This effort is unavailable for automatic routing. Choose another effort or reset Auto."
    : modelErrors[code];
  if (submitted === state.modelPreference && previousSelection &&
      (code !== "model_effort_conflict" || previousSelection.model === submitted.model) &&
      code !== "model_initialization_failed" && !selectionProblem(previousSelection.choice) &&
      !(code === "model_unavailable" && previousSelection.model === submitted.model)) {
    state.modelPreference = previousSelection;
    previousSelection = null;
    persistSelection(state.modelPreference);
    syncModelPill();
    const restored = state.modelPreference.choice;
    reason += " Restored " + (restored === "auto" ? "Auto" : effortNames[efforts.indexOf(restored)]) + ".";
  }
  state.modelWarning = reason;
  return reason;
}
function effortPayload(choice, preference = state.modelPreference) {
  return {model:preference.model, thinking_effort:choice === "auto" ? undefined : choice};
}
function snapshotEffort() {
  const choice = state.modelPreference.choice;
  const manualAuto = state.modelPreference.model === "auto" && choice !== "auto";
  const problem = manualAuto && state.online && !state.registryError
    ? effortLimitation(choice) : selectionProblem(choice);
  if (!problem) {
    clearModelWarning();
    return choice;
  }
  state.modelWarning = problem;
  status(problem, true);
  showPicker(manualAuto ? "effort" : "models");
  return null;
}
function syncModelPill() {
  const {previous} = state.modelPreference;
  const choice = (effortDrag && !effortNotice ? effortDrag.choice : null) ?? state.modelPreference.choice;
  const model = state.modelPreference.model;
  const mode = model === thinkingId ? "thinking" : model === instantId ? "instant" : model;
  const index = efforts.indexOf(efforts.includes(choice) ? choice : previous);
  const label = choice === "invalid" ? "Choose model" : choice === "auto" ? "Auto" : effortNames[index];
  const pill = $("model-pill");
  $("model-pill-label").textContent = "TFA 1.1 · " + label;
  pill.setAttribute("aria-label", "TFA 1.1 " + label + (state.busy ? " for next response" : ""));
  $("ms-level-label").textContent = "TFA 1.1 " + label;
  const slider = $("ms-slider");
  if (slider.valueAsNumber !== index) slider.valueAsNumber = index;
  slider.dataset.auto = String(choice === "auto");
  slider.setAttribute("aria-valuetext", choice === "auto" ? "Automatic. Adjust to choose effort." : label);
  slider.disabled = !model || !state.manualSelection || !state.efforts?.length;
  document.querySelectorAll(".effort-track i").forEach((point, i) => {
    point.classList.toggle("unsupported", Boolean(effortLimitation(efforts[i])));
  });
  const warning = $("ms-update");
  warning.textContent = effortNotice || (slider.disabled && model && state.contract !== undefined
    ? "Manual effort is unavailable on this backend."
    : model === "auto" && state.modelPreference.choice !== "auto" && state.online && !state.registryError
      ? effortLimitation(state.modelPreference.choice) : selectionProblem(state.modelPreference.choice));
  warning.hidden = !warning.textContent;
  const selected = model === "auto" ? state.activeModel : model;
  if ($("model").value !== selected) $("model").value = selected || "";
  for (const option of $("model-choices").children) {
    const key = option.dataset.mode;
    option.setAttribute("aria-checked", String(key === mode));
    option.disabled = !canChooseEffort(key === "thinking" ? previous : key);
    option.tabIndex = key === mode && !option.disabled ? 0 : -1;
  }
}
function positionModelMenu() {
  const menu = [$("effort-menu"), $("model-menu")].find(el => !el.hidden);
  if (!menu) return;
  const anchor = $("model-pill").getBoundingClientRect(), view = window.visualViewport;
  const top = view?.offsetTop || 0, left = view?.offsetLeft || 0;
  const above = anchor.top - top - 18;
  const below = top + (view?.height || innerHeight) - anchor.bottom - 18;
  const downward = above < menu.scrollHeight && below > above;
  menu.style.maxHeight = Math.max(48, downward ? below : above) + "px";
  menu.style.top = downward ? "calc(100% + 8px)" : "auto";
  menu.style.bottom = downward ? "auto" : "calc(100% + 8px)";
  menu.style.maxWidth = Math.max(0, (view?.width || innerWidth) - 20) + "px";
  const x = Math.max(left + 10, Math.min(anchor.right - menu.offsetWidth, left + (view?.width || innerWidth) - menu.offsetWidth - 10));
  menu.style.right = "auto";
  menu.style.left = (x - $("model-switcher").getBoundingClientRect().left) + "px";
}
function showPicker(panel, restore = false) {
  if (effortDrag) finishEffortDrag(false);
  if (panel) { setPlusMenuOpen(false); setHeaderMoreOpen(false); }
  $("effort-menu").hidden = panel !== "effort";
  $("model-menu").hidden = panel !== "models";
  $("model-pill").setAttribute("aria-expanded", String(Boolean(panel)));
  $("ms-top-row").setAttribute("aria-expanded", String(panel === "models"));
  if (!panel) {
    if (restore) $("model-pill").focus({preventScroll:true});
    return;
  }
  syncModelPill();
  positionModelMenu();
  const focus = panel === "models" ? $("model-choices").querySelector('[aria-checked="true"]:enabled') || $("model-choices").firstElementChild : $("ms-top-row");
  focus.focus({preventScroll:true});
}
$("model-pill").onclick = () => {
  const opening = $("effort-menu").hidden && $("model-menu").hidden;
  if (opening && !state.busy && !state.modelLoading && (!state.manualSelection || state.registryError ||
      selectionProblem(state.modelPreference.choice))) loadModels().catch(() => {});
  showPicker(opening ? "effort" : null);
};
$("ms-top-row").onclick = () => showPicker("models");
const effortRange = $("ms-slider");
function previewEffort(event) {
  if (effortDrag?.id !== event.pointerId) return;
  const bounds = effortRange.getBoundingClientRect();
  const radius = (parseFloat(getComputedStyle(effortRange).getPropertyValue("--thumb-size")) || 16) / 2;
  const fraction = (event.clientX - bounds.left - radius) / Math.max(1, bounds.width - 2 * radius);
  const index = Math.round(Math.max(0, Math.min(1, fraction)) * (efforts.length - 1));
  if (effortDrag.choice !== efforts[index]) {
    effortDrag.choice = efforts[index];
    effortNotice = effortLimitation(effortDrag.choice);
    syncModelPill();
  }
}
function finishEffortDrag(commit) {
  if (!effortDrag) return;
  const {id, choice} = effortDrag;
  effortDrag = null;
  if (effortRange.hasPointerCapture(id)) effortRange.releasePointerCapture(id);
  effortNotice = "";
  if (commit && choice) commitSliderEffort(choice);
  else syncModelPill();
  positionModelMenu();
}
effortRange.addEventListener("pointerdown", event => {
  if (effortRange.disabled || effortDrag || !event.isPrimary || event.button !== 0 ||
      !effortRange.setPointerCapture) return;
  effortRange.setPointerCapture(event.pointerId);
  event.preventDefault();
  effortRange.focus({preventScroll:true});
  effortDrag = {id:event.pointerId};
  previewEffort(event);
});
effortRange.addEventListener("pointermove", previewEffort);
effortRange.addEventListener("pointerup", event => {
  if (effortDrag?.id !== event.pointerId) return;
  previewEffort(event);
  finishEffortDrag(true);
});
for (const type of ["pointercancel", "lostpointercapture"]) {
  effortRange.addEventListener(type, event => {
    if (effortDrag?.id === event.pointerId) finishEffortDrag(false);
  });
}
window.addEventListener("blur", () => finishEffortDrag(false));
// Keep native range behavior for keyboard and assistive technology.
effortRange.oninput = () => {
  if (!effortDrag) commitSliderEffort(efforts[effortRange.valueAsNumber]);
};
effortRange.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (effortDrag) {
    if (event.key !== "Escape") event.preventDefault();
    return;
  }
  if (event.key === "Home" || event.key === "End") {
    event.preventDefault();
    commitSliderEffort(event.key === "Home" ? "instant" : "extra_high");
  }
});
for (const option of $("model-choices").children) option.onclick = () => {
  selectEffort(option.dataset.mode === "thinking" ? state.modelPreference.previous : option.dataset.mode);
  showPicker("effort");
};
$("model-switcher").addEventListener("keydown", event => {
  const key = event.key, target = event.target;
  if (key === "Escape") showPicker(null, true);
  else if (target === $("model-pill") && ["ArrowDown","ArrowUp"].includes(key)) showPicker("effort");
  else if (target === $("ms-top-row") && key === "ArrowRight") showPicker("models");
  else if (target === $("ms-top-row") && key === "ArrowDown") $("ms-slider").focus();
  else if (!$("model-menu").hidden && key === "ArrowLeft") showPicker("effort");
  else if (!$("model-menu").hidden && ["ArrowDown","ArrowUp","Home","End"].includes(key)) {
    const rows = [...$("model-choices").querySelectorAll("button:enabled")];
    const i = rows.indexOf(target);
    rows[key === "Home" ? 0 : key === "End" ? rows.length - 1 : (i + (key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length].focus();
  } else return;
  event.preventDefault();
  event.stopPropagation();
});
function dismissPicker(event) {
  if (effortDrag) return;
  if (!$("model-switcher").contains(event.target) && $("model-pill").getAttribute("aria-expanded") === "true") showPicker(null);
}
document.addEventListener("pointerdown", dismissPicker, true);
document.addEventListener("focusin", dismissPicker);
window.addEventListener("resize", positionModelMenu);
window.addEventListener("scroll", positionModelMenu, true);
window.visualViewport?.addEventListener("resize", positionModelMenu);
syncModelPill();

function setOnline(online) {
  state.online = online;
  const indicator = $("connection");
  const label = online ? "Ready" : "Unavailable";
  if (indicator) {
    if (indicator.textContent !== label) indicator.textContent = label;
    indicator.className = "connection " + (online ? "online" : "offline");
  }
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
  if (state.busy || state.modelLoading) return;
  const selector = $("model");
  state.modelLoading = true;
  syncIndicators();
  updateControls();

  try {
    const data = await api("/api/models", {cache:"no-store", signal:AbortSignal.timeout?.(10000)});
    if (state.busy) return;

    if (data.response_engine !== 4 || data.backend_current === false) {
      console.warn("ThinkFrame response engine is older than the installed sources. Restart after generation completes.");
    }
    state.presentationExport = data.presentation_export === true;
    state.contract = data.generation_contract || 1;
    state.targetedContinuation = data.targeted_continuation === true;
    const capabilities = selectionCapabilities(data);
    state.selectionContract = data.model_selection_contract ?? null;
    state.manualSelection = capabilities.compatible;
    state.registryError = "";
    state.effortModels = capabilities.models;
    effortNotice = "";
    state.efforts = Object.keys(capabilities.models);
    if (!state.preferenceMigrated) {
      if (!state.modelPreference.model) state.modelPreference = readModelPreference(null, data.model_aliases);
      if (state.modelPreference.model) {
        persistSelection(state.modelPreference);
        state.preferenceMigrated = true;
      }
    }
    state.temporarySupported = data.temporary_text === true;
    state.models = data.models || [];
    state.chatModels = data.chat_models || state.models;
    state.embeddingModels = data.embedding_models || [];
    state.loadedModels = data.loaded_models || [];
    state.activeModel = data.active_model || state.loadedModels[0] || "";
    state.engineStatus = data.engine_status || (data.engine_running ? "ready" : "stopped");
    state.tunnelStatus = data.tunnel_status || (state.chatModels.length ? "online" : "");
    state.execution = data.execution || "";

    selector.replaceChildren();
    if (!state.chatModels.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No approved chat models";
      selector.append(option);
      state.online = true;
      state.tunnelStatus = "model_unavailable";
      syncModelPill();
      return;
    }

    for (const name of state.chatModels) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = formatModelName(name);
      selector.append(option);
    }

    state.online = true;
    syncModelPill();
    if (!selectionProblem(state.modelPreference.choice)) clearModelWarning();
  } catch (error) {
    if (!state.busy) {
      state.registryError = [401,403].includes(error.httpStatus)
        ? "Model inventory access denied. Check your session."
        : "Cannot reach the model inventory. Reconnect and try again.";
      state.modelWarning = state.registryError;
      state.chatModels = [];
      state.efforts = [];
      state.loadedModels = [];
      state.tunnelStatus = inferTunnelCode(error);
      selector.replaceChildren();
      const option = document.createElement("option");
      option.value = "";
      option.textContent = state.tunnelStatus === "auth_failed"
        ? "Auth failed"
        : state.tunnelStatus === "tunnel_offline"
          ? "Inference unavailable"
          : "Models unavailable";
      selector.append(option);
      throw new Error(state.registryError, {cause:error});
    }
    throw error;
  } finally {
    state.modelLoading = false;
    syncIndicators();
    updateControls();
    if (!effortDrag) positionModelMenu();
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
    const nextConfig = await api("/api/config", { signal: controller.signal, cache:"no-store" });
    if (state.busy || controller.signal.aborted) return;
    state.config = nextConfig;
    setOnline(true);
    if (!wasOnline || !state.chatModels.length || state.tunnelStatus !== "online" ||
        (nextConfig.model_selection_contract ?? null) !== state.selectionContract ||
        (state.manualSelection && state.modelPreference.model && selectionProblem(state.modelPreference.choice))) {
      try {
        await loadModels();
        if (!state.busy && !controller.signal.aborted && (!wasOnline || !wasTunnelHealthy) && state.chatModels.length) {
          if (state.lastOutcome === "interrupted") {
            status("Connected. Checking the saved response.");
          } else if ($("status")?.classList.contains("error")) {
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
        if (!state.busy && !controller.signal.aborted && latestChat.id === state.selected) {
          const lastSaved = latestChat.messages?.[latestChat.messages.length - 1];
          const incompleteInfo = lastSaved?.role === "assistant" ? describeIncompleteStats(lastSaved.stats || lastSaved.metadata, lastSaved.continuation_available) : null;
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

async function readStream(response, onDelta, onStatus, onStats, onReset, onToolStatus, onArtifact, onJob, owner = {}) {
  if (!response.body) throw new Error("Streaming response is empty.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = false;

  let sequence = -1;
  let requestId = owner.requestId;
  const handle = line => {
    if (done || !line.trim()) return;
    const event = JSON.parse(line);
    if (event.request_id && requestId && requestId !== event.request_id) throw new Error("Response request changed.");
    if (event.request_id) requestId = event.request_id;
    if (Number.isInteger(event.sequence)) {
      if ((owner.chatId && owner.chatId !== event.chat_id) ||
          (owner.targetId != null && owner.targetId !== event.target_message_id) ||
          (owner.branch && owner.branch !== event.branch_id)) throw new Error("Response target changed.");
      if (event.sequence <= sequence) return;
      if (event.sequence !== sequence + 1) throw new TypeError("Missing response event.");
      sequence = event.sequence;
    }
    if (event.type === "delta") onDelta(event.text, event);
    else if (event.type === "job" || event.type === "meta") onJob?.(event);
    else if (event.type === "reset") onReset?.();
    else if (event.type === "status") onStatus(event.text, event.phase, event);
    else if (event.type === "tool_status") onToolStatus?.(event);
    else if (event.type === "artifact") onArtifact?.(event.artifact);
    else if (event.type === "plugin_package") owner.onPluginPackage?.(event.package);
    else if (event.type === "plugin_requirements") owner.onPluginRequirements?.(event.requirements);
    else if (event.type === "skill_draft") owner.onSkillDraft?.(event.draft);
    else if (event.type === "stats") onStats?.(event.stats);
    else if (event.type === "cancelled") {
      done = false;
      const err = new Error("Stopped generating.");
      err.code = "cancelled";
      throw err;
    }
    else if (event.type === "done") {
      if (event.stats && typeof event.stats === "object") onStats?.(event.stats);
      done = true;
    }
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

  try {
    while (!done) {
      // Heartbeats renew transport liveness without changing the visible phase.
      let wireTimeout;
      const packet = await Promise.race([
        reader.read(),
        new Promise((_, reject) => {
          wireTimeout = setTimeout(() => reject(new TypeError("Response connection timed out.")), 45000);
        })
      ]).finally(() => clearTimeout(wireTimeout));
      const { value, done: ended } = packet;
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
  } finally {
    // Release this subscriber only. Cancellation of inference uses the scoped API.
    reader.cancel?.()?.catch(() => {});
    reader.releaseLock?.();
  }
  return done;
}

async function submit(event) {
  event.preventDefault();
  if (isCurrentChatGenerating() || ["loading","offline"].includes(document.documentElement.dataset.chatBoot)) return;
  let message = input.value.trim();
  if (!message && !attachment && !state.attachedResources?.length) return;
  if (!message && !attachment && state.attachedResources?.length) message = "Summarize the attached resources.";
  if (attachmentReading) return;
  const attachedMeta = attachment ? { ...attachment } : null;
  if (attachment?.kind === "image") {
    if (message.length > 2000) {
      status("Shorten the image question to 2,000 characters or fewer.", true);
      return;
    }
  } else if (attachment) {
    message = [message || "Summarize the attached files.", "File: " + attachment.name + "\n" + attachment.text].filter(Boolean).join("\n\n");
  }
  if (attachedMeta?.files) {
    for (const item of attachedMeta.files.slice(1)) {
      if (item.text) message += "\n\nFile: " + item.name + "\n" + item.text;
    }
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
  const retryObj = (modeOrRetry && typeof modeOrRetry === "object") ? modeOrRetry : null;
  const reqKind = retryObj?.mode === "continue" ? "continue" : (retryObj?.mode === "retry" || modeOrRetry) ? "retry" : "chat";
  const targetMessageId = retryObj?.targetMessageId ?? null;
  const retry = reqKind !== "chat";
  if (reqKind === "continue" && (!targetMessageId || !state.targetedContinuation)) {
    status("Update the local backend and refresh before continuing this response.", true);
    return;
  }
  if (state.controller || isCurrentChatGenerating() || !state.online || !state.chatModels.length || state.modelLoading || (retry && !state.selected)) return;

  // Snapshot effort for the entire generation/retry flow. Auto leaves existing routing unchanged.
  const temporary = Boolean(state.temporaryChat);
  if (temporary && state.attachedResources.length) {
    status("Use a saved chat for linked resources.", true);
    return;
  }
  stopPlayback();
  const submittedResources = state.attachedResources.slice();
  const submittedDraft = input.value;
  const submittedSelection = state.modelPreference;
  const generationEffort = snapshotEffort();
  if (!generationEffort) return;
  const modelConfig = effortPayload(generationEffort);
  const generationModel = modelConfig.model;
  // Stop any background health check without touching generation controller so polling never races active inference.
  clearTimeout(state.reconnectTimer);
  state.healthController?.abort();

  let controller = new AbortController();
  let signal = controller.signal;
  const localGenId = "gen_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7);
  state.controller = controller;
  state.lastOutcome = "";
  state.generationPhase = "connecting";
  state.generationState = "preparing";
  state.activeRequestId = localGenId;
  state.generatingChatId = state.selected;
  setBusy(true, state.selected, localGenId);
  const start = performance.now();
  let activeRequestId = "";
  let generationChatId = state.selected;
  let retryPrevSnapshot = null;
  let generationTerminal = false;
  let pending = "";
  let continueBaseText = "";
  let stats = {};
  let failure = "";
  let failureCode = "";
  let sent = false;
  let attempted = false;
  const idempotencyKey = globalThis.crypto?.randomUUID?.();
  let receivingDeltas = false;
  let streamCompleted = false;
  let rafId = 0;

  let currentThink = false;
  let skippedThinking = false;
  let stopRequestedByUser = false;
  let cancelTimeout;

  status("");
  let userEntry = null;
  let answer = null;
  let liveArtifactCard = null;
  let lastToolData = null;
  const streamedArtifacts = [];

  // Override stop handler hook cleanly so user Stop cancels both browser stream and backend inference.
  state.cancelCurrentGeneration = () => {
    stopRequestedByUser = true;
    generationTerminal = true;
    status("Stopping generation…", "warning");
    if (!activeRequestId) {
      // The HTTP request may have reached the producer before its metadata arrived.
      if (!attempted) controller.abort();
      else cancelTimeout = setTimeout(() => controller.abort(), 3500);
      return;
    }
    clearTimeout(cancelTimeout);
    const cancelPayload = { request_id: activeRequestId, conversation_id: temporary ? "temporary" : generationChatId };
    cancelTimeout = setTimeout(() => controller.abort(), 3500);
    (window.workspaceFetch || fetch)("/api/chat/cancel", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cancelPayload), keepalive: true
    }).catch(() => controller.abort());
  };

  try {
    if (reqKind === "retry" || reqKind === "continue") {
      await ensureSlotReadyBeforeRetry(6500);
    }
    if (!retry) {
      userScrolledUp = false;
      lastTranscriptTop = 0;
      const liveAtts = (uploadedFile?.files || [uploadedFile]).filter(f => f?.kind === "image").map(f =>
        ({kind: "image", name: f.name, url: "data:image/jpeg;base64," + f.base64}));
      userEntry = addMessage("user", message, { attachments: liveAtts });
      state.drafts.delete(state.selected);
      try { sessionStorage.removeItem("tfa:resume:" + state.selected); sessionStorage.removeItem("tfa:pending:"+state.selected); } catch {}
      state.drafts.delete("__new__");
      input.value = "";
      resizeInput();
      clearAttachment();
  state.attachedResources = [];
  renderResourceChips();
    } else if (retry) {
      if (reqKind === "continue") {
        continueBaseText = String(retryObj.source.content || "");
        pending = continueBaseText;
      }
      const targetNode = targetMessageId != null
        ? messages.querySelector(`.message.assistant[data-message-id="${CSS.escape(String(targetMessageId))}"]`)
        : null;
      if (!targetNode && messages.lastElementChild?.classList.contains("msg-actions")) messages.lastElementChild.remove();
      if (targetMessageId != null && (!targetNode || state.selected !== generationChatId || signal.aborted)) {
        throw new Error("This response changed. Refresh the conversation.");
      }
      if (targetNode) {
        const textEl = targetNode.querySelector(".message-text");
        const actionsEl = targetNode.querySelector(".msg-actions");
        const artifactEl = targetNode.querySelector(".artifact-list");
        const prevThinking = targetNode.querySelector(".response-wait, .thinking-panel");
        retryPrevSnapshot = {
          article: targetNode,
          nodes: textEl ? [...textEl.childNodes] : [],
          actionsNodes: actionsEl ? [...actionsEl.childNodes] : [],
        };
        clearPreviousOutcome(targetNode);
        if (prevThinking) prevThinking.remove();
        const thinkingPanel = createThinkingPanel();
        thinkingPanel.element.dataset.active = "true";
        if (textEl) {
          targetNode.insertBefore(thinkingPanel.element, textEl);
          if (reqKind !== "continue") textEl.replaceChildren();
          delete textEl._tfBlockCache;
        }
        answer = {
          article: targetNode,
          text: textEl,
          artifactList: artifactEl,
          actions: actionsEl,
          thinking: thinkingPanel,
          addArtifactCard(initialData) {
            const card = createArtifactCard(initialData);
            if (artifactEl) {
              artifactEl.append(card.element);
              artifactEl.hidden = false;
            }
            return card;
          },
          setThinking(visible, label = "Thinking...", patch = {}) {
            thinkingPanel.update({ visible, label, ...patch });
          }
        };
      }
    } else if (messages.lastElementChild?.classList.contains("msg-actions")) {
      messages.lastElementChild.remove();
    }

    if (!answer) {
      answer = addMessage("assistant", pending, {
        render: Boolean(pending),
        thinking: true
      });
    }
    if (!state.selected && !temporary) {
      const created = await api("/api/chats", json("POST", state.fork ? { fork: state.fork } : {}));
      if (signal.aborted || state.selected || !answer.article.isConnected) throw new DOMException("Cancelled", "AbortError");
      state.selected = created.id;
      state.fork = null;
      generationChatId = state.selected;
      state.generatingChatId = state.selected;
      state.pendingNewChatGen = null;
      setChatGenState(state.selected, {
        state: "preparing",
        requestId: localGenId,
        controller,
        cancelFn: state.cancelCurrentGeneration
      });
      updateUrlForChat(state.selected, true);
      refresh().catch(() => {});
      updateControls();
    }
    state.liveArticle = answer.article;
    renderHistory();
    state.generationPhase = reqKind === "continue" ? "generating" : "preparing";
    syncIndicators();

    let cursor = pending ? 1 : 0, revision = 0;
    let paintScheduled = false;
    const notePaint = () => {
      if (paintScheduled || !answer?.text.textContent.trim() || !answer.article.isConnected) return;
      paintScheduled = true;
      const node = answer.text;
      requestAnimationFrame(() => requestAnimationFrame(() => {
        if (!node.isConnected || document.hidden || !node.textContent.trim()) return;
        performance.clearMeasures("tfa-first-visible");
        performance.measure("tfa-first-visible", {start, end:performance.now()});
      }));
    };
    const scheduleRender = () => {
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        if (!answer?.article.isConnected || !receivingDeltas) return;
        answer.text.classList.add("is-streaming");
        if (window.renderMarkdownIncremental) {
          window.renderMarkdownIncremental(answer.text, pending, txt => copyText(txt));
        } else {
          answer.text.textContent = pending;
        }
        notePaint();
        handleAutoScroll();
      });
    };

    const runStreamAttempt = async (reqType) => {
      const explicitSkills = [];
      const explicitPlugins = [];
      for (const m of (message || "").matchAll(/@"([^"]+)"|@([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})/g)) {
        const tok = (m[1] || m[2] || "").trim().toLowerCase();
        if (!tok) continue;
        const sk = (cachedUserSkills || []).find(s => s.enabled && (s.name || "").toLowerCase() === tok);
        if (sk && !explicitSkills.includes(sk.id)) explicitSkills.push(sk.id);
        const pl = [...(cachedUserPlugins || []), ...(cachedMcpServers || [])].find(p => p.enabled && (p.name || "").toLowerCase() === tok);
        if (pl && !explicitPlugins.includes(pl.id)) explicitPlugins.push(pl.id);
      }

      const payload = {
        chat_id: temporary ? "temporary" : generationChatId,
        temporary_history: temporary ? state.temporaryTurns.slice(-8) : [],
        ...modelConfig,
        temporary: Boolean(state.temporaryChat),
        custom_instructions: $("pref-instructions")?.value?.trim() || null,
        response_length: $("pref-length")?.value || "auto",
        language: $("pref-language")?.value || "auto",
        use_memory: $("pref-memory") ? Boolean($("pref-memory").checked) : true,
        use_web_search: $("pref-web-search") ? Boolean($("pref-web-search").checked) : true,
        attached_resources: submittedResources,
        selected_skills: explicitSkills,
        selected_plugins: explicitPlugins,
        selected_capability: state.selectedCapability || null,
        existing_plugin_package: state.activePluginPackage || null,
        plugin_requirement_selection: state.pendingPluginRequirementSelection || null,
      };
      state.pendingPluginRequirementSelection = null;
      if (idempotencyKey) payload.idempotency_key = idempotencyKey;
      if (reqType === "chat") {
        payload.message = message;
        if (uploadedFile?.files) payload.uploaded_files = uploadedFile.files.filter(f => f.kind === "image");
        else if (uploadedFile && (!temporary || uploadedFile.kind === "image")) payload.uploaded_file = uploadedFile;
      } else if (targetMessageId != null) {
        if (retryObj?.source) {
          payload.branch_id = retryObj.source.branch_id || "main";
          payload.version_index = retryObj.source.selected_version || 0;
          payload.source_version_id = retryObj.source.versions?.[payload.version_index]?.version_id;
          payload.source_generation_id = retryObj.source.generation_id || "";
        }
        payload.message_id = targetMessageId;
      } else if (retryObj?.pendingUser) {
        const user = retryObj.pendingUser;
        payload.pending_user_id = user.id;
        payload.pending_version_id = user.versions?.[user.selected_version || 0]?.version_id;
      }
      attempted = true;

      const endpoint = reqType === "continue" ? "/api/continue" : reqType === "retry" ? "/api/retry" : "/api/chat";
      const response = await (window.workspaceFetch || fetch)(endpoint, json("POST", payload, signal));
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        const err = new Error(data.error || data.detail?.message || (typeof data.detail === "string" && data.detail) || ("Request failed (" + response.status + ")"));
        err.code = data.detail?.code || data.code || "";
        err.httpStatus = response.status;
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
          if (stopRequestedByUser || signal.aborted) return;
          if (delta.trim()) answer.thinking?.update({phase:"streaming"});
          if (delta.trim() && (!receivingDeltas || state.generationPhase !== "generating")) {
            receivingDeltas = true;
            state.generationPhase = "generating";
            state.generationState = "generating";
            setChatGenState(generationChatId, {state:"generating", phase:"streaming"});
            syncIndicators();
            status("");

          }
          pending += delta;
          cursor++;
          if (generationChatId && activeRequestId && !temporary)
            replayCheckpoint={chatId:generationChatId,requestId:activeRequestId,targetId:targetMessageId??null,content:pending,cursor,revision};
          scheduleRender();
        },
        (_, phase, ev) => {
          if (generationTerminal || stopRequestedByUser || phase === "generating" || phase === "streaming") return;
          if (phase === "alternate_model") {
            showToast("The selected model is unavailable. Using another approved local model for this response.");
          }
          state.generationPhase = phase || "preparing";
          setChatGenState(generationChatId, {phase:state.generationPhase});
          answer.thinking?.update({...(ev || {}), phase: state.generationPhase, reasoning_active: ev?.reasoning_active});
          syncIndicators();
        },
        value => {
          stats = value || {};
        },
        () => {
          if (stopRequestedByUser) return;
          continueBaseText = "";
          cursor = 0;
          revision++;
          pending = "";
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
          if (jobEv.request_id) {
            activeRequestId = jobEv.request_id;
            answer?.thinking?.bindRequest(activeRequestId);
            state.activeRequestId = jobEv.request_id;
            setChatGenState(generationChatId, { requestId: activeRequestId, cancelFn: state.cancelCurrentGeneration });
            if (answer?.article) answer.article.dataset.generationId = activeRequestId;
            if (stopRequestedByUser) {
              clearTimeout(cancelTimeout);
              state.cancelCurrentGeneration?.();
            }
          }
          if (typeof jobEv.think === "boolean") currentThink = jobEv.think;
          if (jobEv.skipped_thinking) skippedThinking = true;
        }, {
          chatId: payload.chat_id,
          targetId: targetMessageId,
          branch: payload.branch_id,
          onPluginPackage(pkg) {
            if (!pkg) return;
            state.activePluginPackage = pkg;
            if (answer) renderPluginPackageCard(answer, pkg);
          },
          onPluginRequirements(reqInfo) {
            if (!reqInfo || !answer) return;
            renderPluginRequirementsCard(answer, reqInfo);
          },
          onSkillDraft(draft) {
            if (!draft || !answer) return;
            renderSkillDraftCard(answer, draft);
          }
        }
      );
    };

    state.cancelReason = "";
    let attemptError = null;
    try {
      streamCompleted = await runStreamAttempt(reqKind);
    } catch (err) {
      attemptError = err;
    }

    // A dropped response can precede the meta frame. Match the accepted submission
    // by its digest, never by similar prompt text or the last assistant on screen.
    if (!retry && !temporary && !activeRequestId && attempted && idempotencyKey &&
        !signal.aborted && !stopRequestedByUser && (attemptError instanceof TypeError || !attemptError)) {
      try {
        const data = await crypto.subtle.digest("SHA-256",new TextEncoder().encode(idempotencyKey));
        const digest = Array.from(new Uint8Array(data), n => n.toString(16).padStart(2,"0")).join("");
        for (let lookup=0; lookup<3 && !signal.aborted && !stopRequestedByUser; lookup++) {
          if (lookup) await new Promise(resolve=>setTimeout(resolve,300*lookup));
          const chat = await api("/api/chats/" + encodeURIComponent(generationChatId),{signal});
          const user = chat.messages.find(m=>m.role==="user" && m.metadata?.submission===digest);
          if (!user) continue;
          sent = true;
          const match = chat.messages.find(m=>m.role==="assistant" && m.parent_id===user.id);
          if (!match?.generation_id) continue;
          activeRequestId = match.generation_id;
          setChatGenState(generationChatId,{requestId:activeRequestId,cancelFn:state.cancelCurrentGeneration});
          break;
        }
      } catch (error) { if (signal.aborted) attemptError=error; }
    }

    // Rejoin only an interrupted transport. Explicit cancellation and model errors are terminal.
    if (!streamCompleted && !temporary && activeRequestId && !signal.aborted &&
        !stopRequestedByUser && (!attemptError || attemptError instanceof TypeError)) {
      try {
        state.generationState = "reconnecting";
        answer.thinking?.update({ phase: "reconnecting" });
        const path = "/api/chats/" + encodeURIComponent(generationChatId);
        const replay = await (window.workspaceFetch || fetch)(
          path + "/generation/" + encodeURIComponent(activeRequestId) + "?since=" + revision + "&cursor=" + cursor, {signal, cache:"no-store"});
        if (replay.ok) {
          let received = pending;
          await readStream(replay, delta => {
            if (stopRequestedByUser || signal.aborted) return;
            received += delta;
            if (delta.trim()) answer.thinking?.update({phase:"streaming"});
            if (received.trim()) {
              if (!receivingDeltas) {
                receivingDeltas = true;
                state.generationState = "generating";
              }
              pending = received;
              scheduleRender();
            }
          }, (_, phase, event) => {
            if (!stopRequestedByUser) answer.thinking?.update(event);
          }, null, () => { received = ""; }, null, null, null, {requestId:activeRequestId,chatId:generationChatId,targetId:targetMessageId});
        }
        const saved = await api(path, {signal});
        const final = saved.messages?.find(m => m.generation_id === activeRequestId && m.role === "assistant");
        if (final && ["completed", "truncated"].includes(final.generation_status)) {
          pending = final.content;
          stats = final.metadata || stats;
          streamCompleted = true;
          attemptError = null;
        }
      } catch (error) {
        if (signal.aborted) attemptError = error;
      }
    }

    if (attemptError) {
      throw attemptError;
    }

    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    answer?.text?.classList.remove("is-streaming");
    if (window.renderMarkdown && answer) {
      const selection = window.getSelection();
      const reading = selection && !selection.isCollapsed && answer.text.contains(selection.anchorNode);
      const render = (reading || answer.text._tfBlockCache) && window.renderMarkdownIncremental
        ? window.renderMarkdownIncremental : window.renderMarkdown;
      render(answer.text, pending, txt => copyText(txt));
      notePaint();
      if (!reading) answer.text.querySelectorAll(".code-card").forEach(card => card.finishHighlight?.());
      window.ThinkFrameWidgets?.enhanceContainer(answer.text);
    }
    if (!streamCompleted) {
      if (signal.aborted && (stopRequestedByUser || state.cancelReason === "deleted")) {
        failureCode = "cancelled";
        failure = "Response cancelled.";
        state.generationState = "cancelled";
        answer.thinking?.fail("Response cancelled.", "cancelled");
      } else {
        failureCode = "stream_interrupted";
        failure = pending
          ? "Response interrupted mid-stream. Partial answer preserved."
          : "Stream ended before completion. Click Retry to run again.";
        state.generationState = "failed";
        answer.thinking?.fail("Connection interrupted.", "stream_interrupted");
      }
    } else {
      state.tunnelStatus = "online";
      state.generationState = "completed";
      renderGeneratedImage(answer,stats?.generated_image);
      answer.thinking?.complete({
        thinkingMs: stats?.thinking_ms,
        measured: stats?.reasoning_measured,
        thoughtDurationS: stats?.thought_duration_s,
        thinkingSummary: stats?.thinking_summary,
        think: currentThink || stats?.think === true,
        finalActivities: stats?.activities
      });
    }
  } catch (error) {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    answer?.text?.classList.remove("is-streaming");
    if (pending && answer?.article.isConnected) {
      window.renderMarkdownIncremental(answer.text, pending, txt => copyText(txt));
    }
    if (liveArtifactCard && !streamedArtifacts.length) {
      liveArtifactCard.update({
        state: "failed",
        status: "failed",
        error: error.message || "Generation failed."
      });
    }
    const abortedByUser = error.code === "cancelled" || stopRequestedByUser || signal.aborted;
    state.generationState = abortedByUser ? "cancelled" : "failed";
    failureCode = abortedByUser ? "cancelled" : (error.code || "");
    if (error.stats && typeof error.stats === "object") {
      stats = { ...stats, ...error.stats };
    }
    const friendlyErrorMsg = getFriendlyErrorMessage(error, reqKind);
    failure = friendlyErrorMsg;
    if (answer?.thinking) {
      const panelFailLabel = abortedByUser
        ? "Generation stopped."
        : failureCode === "token_budget_exhausted"
          ? "The answer is incomplete."
          : failureCode === "timeout"
            ? "Generation timed out."
            : (failureCode === "auth_failed" || failureCode === "model_not_found")
              ? "Model unavailable."
              : reqKind === "retry"
                ? "Couldn't regenerate this response."
                : "Connection lost. Please try again.";
      answer.thinking.fail(panelFailLabel, failureCode);
    }
    if (reqKind === "retry" && retryPrevSnapshot && !pending) {
      // Restore previous successful response if regeneration failed before producing output
      if (retryPrevSnapshot.article && answer?.text) {
        answer.text.replaceChildren(...retryPrevSnapshot.nodes);
        if (answer.actions && retryPrevSnapshot.actionsNodes.length) {
          answer.actions.replaceChildren(...retryPrevSnapshot.actionsNodes);
        }
        const errBox = document.createElement("div");
        errBox.className = "msg-inline-error";
        const errTxt = document.createElement("span");
        errTxt.textContent = friendlyErrorMsg;
        const retryAgainBtn = makeActionBtn("Retry", "Retry regeneration", () => runGeneration(null, { mode: "retry", targetMessageId, source:retryObj?.source }), "action-btn retry retry-emphasis");
        errBox.append(errTxt, retryAgainBtn);
        retryPrevSnapshot.article.insertBefore(errBox, answer.actions);
      }
    }

  } finally {
    generationTerminal = true;
    clearTimeout(cancelTimeout);
    const deletedDuringRun = state.cancelReason === "deleted";

    state.cancelReason = "";
    state.cancelCurrentGeneration = null;
    answer?.thinking?.destroy();
    let historyWarning = "";

    if (temporary && state.temporaryChat && failure && !pending && answer?.article.isConnected) {
      answer.thinking?.element?.remove();
      const note = document.createElement("div");
      note.className = "response-failure";
      note.setAttribute("role","status");
      note.textContent = failureCode === "cancelled" ? "Generation stopped."
        : failureCode === "format_mismatch" ? "The response didn’t meet the requested format."
        : failureCode === "model_initialization_failed" ? "This response could not start. Please try again shortly."
        : "The response couldn’t be completed.";
      const retryTurn = makeActionBtn("Retry response","Retry temporary response",()=>{
        if (state.busy || !state.temporaryChat || !answer.article.isConnected || !userEntry?.article.isConnected) return;
        if (messages.lastElementChild !== answer.article || input.value.trim()) {
          status("Retry the latest turn with an empty composer.",true);
          return;
        }
        userEntry.article.remove();
        answer.article.remove();
        runGeneration(message,false);
      });
      answer.actions.replaceChildren(note,retryTurn);
    } else if (temporary && state.temporaryChat && pending && answer?.article.isConnected) {
      if (streamCompleted) state.temporaryTurns = [...state.temporaryTurns, {role:"user", content:message}, {role:"assistant", content:pending}].slice(-8);
      attachAssistantToolbar(answer, pending, { stats });
    } else if (!temporary && state.selected && state.selected === generationChatId && !state.deletedChatIds.has(state.selected) && sent) {
      try {
        // Capture scroll position before refreshing chat
        const shouldPreserveScroll = true;

        
        let saved;
        for (let read = 0; read < 3; read++) {
          try {
            saved = await api("/api/chats/" + encodeURIComponent(generationChatId));
            break;
          } catch (error) {
            if (read === 2 || [401,403,404].includes(error.status) || signal.aborted || generationChatId !== state.selected) throw error;
            if (answer?.article.isConnected && !streamCompleted) answer.thinking?.update({phase:"reconnecting"});
            await new Promise(resolve => setTimeout(resolve, 250 * (read + 1)));
          }
        }
        // Never replace visible output with an empty checkpoint from this same generation.
        if (activeRequestId && pending.trim() && state.selected === generationChatId) {
          const checkpoint = saved.messages?.find(m => m.role === "assistant" &&
            m.generation_id === activeRequestId && (targetMessageId == null || m.id === targetMessageId));
          if (checkpoint && ["failed","interrupted","cancelled"].includes(checkpoint.generation_status) &&
              !checkpoint.content?.trim()) {
            checkpoint.content = pending;
            checkpoint.generation_status = stopRequestedByUser ? "cancelled" : "interrupted";
            historyWarning = "This partial answer is visible only here. Copy it before refreshing.";
          }
        }
        if (!retry && state.selected === generationChatId && pending && (!saved.messages?.length || saved.messages[saved.messages.length - 1].role !== "assistant")) {
          if (stats && Object.keys(stats).length) {
            stats = { ...stats, model: stats.model || generationModel };
          }
          showChat(saved, shouldPreserveScroll, Boolean(failure));
          const partial = addMessage("assistant", pending, { render: true });
          attachAssistantToolbar(partial, pending, {
            canRetry: true,
            canContinue: Boolean(pending.trim()),
            retryLabel: "Retry response",
            stats,
            incompleteNote: describeIncompleteStats({ ...(stats || {}), interrupted: true, termination_reason: failureCode || stats?.termination_reason })?.label || "Response was interrupted before finishing."
          });
        } else if (state.selected === generationChatId) {
          const lastMsg = saved.messages?.find(m => m.role === "assistant" &&
            (targetMessageId != null ? m.id === targetMessageId : activeRequestId && m.generation_id === activeRequestId));
          if (lastMsg && activeRequestId && lastMsg.generation_id === activeRequestId) {
            if (streamedArtifacts.length && (!lastMsg.artifacts || !lastMsg.artifacts.length)) {
              lastMsg.artifacts = streamedArtifacts;
            }
            const mergedStats = {
              ...(lastMsg.stats || {}),
              ...stats,
              model: stats.model || lastMsg.stats?.model || generationModel,
              think: stats.think ?? lastMsg.stats?.think ?? currentThink,
              thinking_ms: stats.thinking_ms ?? lastMsg.stats?.thinking_ms,
              skipped_thinking: Boolean(skippedThinking || stats.skipped_thinking || lastMsg.stats?.skipped_thinking)
            };
            const key = state.selected + ":" + (lastMsg.id || (saved.messages.length - 1));
            if (buildStatsEntries(mergedStats).length) {
              lastMsg.stats = mergedStats;
              state.statsMap.set(key, mergedStats);
            }
            if (failure && activeRequestId && lastMsg.generation_id === activeRequestId &&
                ["completed", "truncated"].includes(lastMsg.generation_status) && !stopRequestedByUser && !deletedDuringRun) {
              // Backend already persisted the complete response; reconcile cleanly without false Retry/Connection interrupted
              failure = "";
              failureCode = "";
              streamCompleted = true;
              state.tunnelStatus = "online";
              state.generationState = "completed";
              state.lastOutcome = "";
              state.interruptedReason = "";
            }
          }
          showChat(saved, shouldPreserveScroll, !retry && Boolean(failure), {
            liveAnswer: answer,
            liveUser: streamCompleted && !retry ? userEntry : null, liveText: pending
          });
          if (failure && targetMessageId != null && !stopRequestedByUser &&
              lastMsg && lastMsg.generation_id !== activeRequestId && lastMsg.content?.trim()) {
            const owner = messages.querySelector('.message.assistant[data-message-id="' + CSS.escape(String(targetMessageId)) + '"]');
            if (owner && !owner.querySelector(".msg-inline-error")) {
              const note = document.createElement("div");
              note.className = "msg-inline-error";
              note.setAttribute("role","status");
              note.append("Couldn’t finish the new version. Your previous answer is preserved. ",
                makeActionBtn("Retry","Retry this message",()=>runGeneration(null,{mode:reqKind,targetMessageId,source:lastMsg})));
              owner.append(note);
            }
          }
          if (failure && lastToolData && !streamedArtifacts.length && !messages.querySelector(".response-failure,.msg-inline-error")) {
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
        if (streamCompleted && pending && answer?.article.isConnected && !answer.actions.childElementCount) {
          attachAssistantToolbar(answer, pending, {stats});
        }
      }

      // Sidebar I/O must not hold the composer in the generating state.
      void refresh().then(() => {
        if (state.selected !== generationChatId || state.deletedChatIds.has(generationChatId)) return;
        const curEntry = state.chats.find(c => c.id === state.selected);
        const curTitle = String(curEntry?.title || "").trim();
        if (curEntry?.title_pending || !curTitle || curTitle === "New chat" || curTitle === "Untitled") {
          _pollAutoTitle(state.selected);
        }
      }).catch(error => {
        if (!historyWarning && !failure && !state.busy && state.selected === generationChatId) status(error.message, true);
      });
    } else if (!sent && retry && generationChatId === state.selected) {
      if (retryPrevSnapshot) {
        answer?.text?.replaceChildren(...retryPrevSnapshot.nodes);
        answer?.actions?.replaceChildren(...retryPrevSnapshot.actionsNodes);
      } else answer?.article.remove();
      const saved = await api("/api/chats/" + encodeURIComponent(generationChatId)).catch(() => null);
      if (saved && state.selected === generationChatId) showChat(saved, true);
    } else if (!sent && failure && userEntry) {
      userEntry.article.remove();
      answer?.article.remove();
      if (!retry && !input.value && generationChatId === state.selected) {
        input.value = submittedDraft || (uploadedFile ? "" : message);
        state.attachedResources = submittedResources;
        renderResourceChips();
        if (uploadedFile) {
          attachment = uploadedFile;
          renderTFMAttachment();
        }
        resizeInput();
      }
      if (!messages.children.length) { $("welcome").hidden = false; syncWelcomeState(); }
    }

    clearChatGenState(generationChatId, localGenId);
    if (activeRequestId) clearChatGenState(generationChatId, activeRequestId);
    state.pendingNewChatGen = null;

    renderHistory();
    if (deletedDuringRun || failureCode === "cancelled" || generationChatId !== state.selected) {
      state.lastOutcome = "";
      state.interruptedReason = "";
      status("");
    } else if (failure && (targetMessageId != null
        ? messages.querySelector('.message.assistant[data-message-id="' + CSS.escape(String(targetMessageId)) + '"]')
        : messages.lastElementChild)?.querySelector(".response-failure, .msg-inline-error, .msg-incomplete-note")) {
      state.lastOutcome = "interrupted";
      state.interruptedReason = failureCode;
      status(historyWarning, Boolean(historyWarning));
    } else if (failure && Object.hasOwn(modelErrors, failureCode)) {
      state.lastOutcome = "";
      state.interruptedReason = "";
      state.modelWarning = rejectEffort(submittedSelection, failureCode);
      status(state.modelWarning, true);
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

    if (state.controller === controller) state.controller = null;
    const restoreFocus = document.activeElement === document.body || $("composer").contains(document.activeElement);
    state.generatingChatId = null;
    state.liveArticle = null;
    if (!state.chatGenerations.size) setBusy(false, generationChatId, localGenId);
    else { syncIndicators(); updateControls(); }
    resizeInput();
    if (restoreFocus && $("settings-page")?.hidden && !document.querySelector("main").inert) input.focus({ preventScroll: true });
  }
}
function syncSidebar() {
  const mobile = matchMedia("(max-width: 900px)").matches;
  const sidebar = $("sidebar");
  const expanded = mobile ? sidebar.classList.contains("open") : !document.querySelector(".shell").classList.contains("collapsed");
  const drawerOpen = mobile && expanded;
  const toggle = $("close-sidebar");
  toggle.title = mobile ? "Close sidebar" : expanded ? "Collapse sidebar" : "Expand sidebar";
  toggle.setAttribute("aria-label", toggle.title);
  toggle.setAttribute("aria-controls", "sidebar");
  toggle.setAttribute("aria-expanded", String(expanded));
  document.querySelector("main").inert = drawerOpen;
  sidebar.inert = mobile && !expanded;
  $("backdrop").hidden = !drawerOpen;
  $("open-sidebar").setAttribute("aria-expanded", String(expanded));
}
function showConfirmDialog({ title = "Confirm action", message = "", confirmLabel = "Confirm", danger = false } = {}) {
  const dlg = $("app-confirm-dialog");
  if (!dlg || typeof dlg.showModal !== "function") return Promise.resolve(false);
  if ($("app-confirm-title")) $("app-confirm-title").textContent = title;
  if ($("app-confirm-desc")) $("app-confirm-desc").textContent = message;
  const okBtn = $("app-confirm-ok");
  const cancelBtn = $("app-confirm-cancel");
  const closeBtn = $("app-confirm-close");
  if (okBtn) {
    okBtn.textContent = confirmLabel;
    okBtn.classList.toggle("confirm-danger", Boolean(danger));
  }
  return new Promise(resolve => {
    let settled = false;
    const finish = val => {
      if (settled) return;
      settled = true;
      okBtn?.removeEventListener("click", onOk);
      cancelBtn?.removeEventListener("click", onCancel);
      closeBtn?.removeEventListener("click", onCancel);
      dlg.removeEventListener("close", onClose);
      if (dlg.open) dlg.close();
      resolve(val);
    };
    const onOk = () => finish(true);
    const onCancel = () => finish(false);
    const onClose = () => finish(false);
    okBtn?.addEventListener("click", onOk);
    cancelBtn?.addEventListener("click", onCancel);
    closeBtn?.addEventListener("click", onCancel);
    dlg.addEventListener("close", onClose);
    dlg.showModal();
  });
}

function setSidebar(open) {
  const sidebar = $("sidebar");
  const wasOpen = sidebar.classList.contains("open");
  if (open && matchMedia("(min-width: 901px)").matches) {
    $("shell")?.classList.remove("collapsed");
    try { localStorage.setItem("ai-app-sidebar-collapsed", "false"); } catch {}
    sidebar.classList.remove("open");
  } else {
    sidebar.classList.toggle("open", open);
  }
  syncSidebar();
  if (!open && wasOpen) $("open-sidebar").focus();
}
matchMedia("(max-width: 900px)").addEventListener("change", event => {
  $("sidebar").classList.remove("open");
  $("shell").classList.toggle("collapsed", !event.matches && desktopCollapsed());
  syncSidebar();
}, { passive: true });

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
$("composer").addEventListener("submit", submit);
$("stop").addEventListener("click", () => {
  const targetChatId = state.selected;
  const activeGen = getSelectedGenState();
  if (activeGen?.state === "cancelling") return;
  const targetReqId = activeGen?.requestId || null;
  if (!activeGen && state.generatingChatId !== targetChatId) return;
  if (activeGen) {
    setChatGenState(targetChatId, { state: "cancelling" });
    updateControls();
  }
  status("Stopping generation…", "warning");
  if (recovery) detachRecovery();
  if (activeGen?.cancelFn) {
    activeGen.cancelFn();
  } else if (!activeGen?.remote && state.generatingChatId === targetChatId && state.cancelCurrentGeneration) {
    state.cancelCurrentGeneration();
  } else {
    if (!targetReqId) return;
    const cancelPayload = { request_id: targetReqId, conversation_id: targetChatId || null };
    (window.workspaceFetch || fetch)("/api/chat/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cancelPayload),
      keepalive: true
    }).catch(() => {});
  }
  // Bounded cancellation acknowledgement watchdog (3.5s) to prevent permanently stuck Stop state
  setTimeout(async () => {
    const cur = getChatGenState(targetChatId);
    if (!cur || cur.state !== "cancelling" || cur.requestId !== targetReqId) return;
    try {
      const convParam = targetChatId ? `?conversation_id=${encodeURIComponent(targetChatId)}` : "";
      const st = await api(`/api/generation-state${convParam}`);
      if (!st?.request_id && !state.controller && !cur.remote) {
        clearChatGenState(targetChatId, cur.requestId);
        if (!state.chatGenerations.size && !state.pendingNewChatGen) {
          setBusy(false, targetChatId, cur.requestId);
        } else {
          syncIndicators();
          updateControls();
        }
        if (targetChatId && state.selected === targetChatId) {
          const saved = await api(`/api/chats/${encodeURIComponent(targetChatId)}`).catch(() => null);
          if (saved && state.selected === targetChatId && !state.controller) showChat(saved, true, false);
        }
        status("");
      }
    } catch {}
  }, 3500);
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

function desktopCollapsed() {
  try { return localStorage.getItem("ai-app-sidebar-collapsed") === "true"; }
  catch { return false; }
}
if (matchMedia("(min-width: 901px)").matches && desktopCollapsed()) {
  $("shell").classList.add("collapsed");
}

$("open-sidebar")?.addEventListener("click", () => {
  setSidebar(true);
  if (matchMedia("(max-width: 900px)").matches) {
    $("close-sidebar")?.focus();
  } else {
    $("new-chat")?.focus();
  }
});

$("close-sidebar")?.addEventListener("click", () => {
  if (matchMedia("(min-width: 901px)").matches) {
    const collapsed = $("shell")?.classList.toggle("collapsed");
    try { localStorage.setItem("ai-app-sidebar-collapsed", String(Boolean(collapsed))); } catch {}
    syncSidebar();
  } else {
    setSidebar(false);
  }
});

// Sidebar More menu, Customize sidebar & conversation title menu
const SIDEBAR_NAV_STORAGE_KEY = "tf-sidebar-nav-v1";
const SIDEBAR_NAV_ITEMS = [
  {
    id: "projects",
    label: "Projects",
    defaultPlacement: "primary",
    primaryBtnId: "side-projects-toggle",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path></svg>',
    action: () => openProjectDialog()
  },
  {
    id: "plugins",
    label: "Plugins",
    defaultPlacement: "primary",
    primaryBtnId: "side-apps-btn",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7.5" height="7.5" rx="1.5"></rect><rect x="13.5" y="3" width="7.5" height="7.5" rx="1.5"></rect><rect x="3" y="13.5" width="7.5" height="7.5" rx="1.5"></rect><rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1.5"></rect></svg>',
    action: () => openAppsDirectory()
  },
  {
    id: "library",
    label: "Library",
    defaultPlacement: "primary",
    primaryBtnId: "side-library-btn",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="3"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><path d="M21 15l-5-5L5 21"></path></svg>',
    action: () => $("side-library-btn")?.click()
  },
  {
    id: "workspace",
    label: "Workspace",
    defaultPlacement: "more",
    primaryBtnId: "side-workspace-btn",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"></polyline><polyline points="8 6 2 12 8 18"></polyline></svg>',
    action: () => openWorkspaceModal()
  },
  {
    id: "images",
    label: "Images",
    defaultPlacement: "more",
    primaryBtnId: "side-images-btn",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="3"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><path d="M21 15l-5-5L5 21"></path></svg>',
    action: () => {
      if (typeof newChat === "function" && state.selected) newChat();
      input.value = "Generate an image of ";
      resizeInput();
      updateControls();
      input.focus({ preventScroll: true });
    }
  },
  {
    id: "research",
    label: "Deep research",
    defaultPlacement: "more",
    primaryBtnId: "side-research-btn",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"></circle><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"></path></svg>',
    action: () => {
      if (typeof newChat === "function" && state.selected) newChat();
      input.value = "Research in depth: ";
      resizeInput();
      updateControls();
      input.focus({ preventScroll: true });
    }
  }
];

function getDefaultSidebarNavPrefs() {
  const out = {};
  for (const item of SIDEBAR_NAV_ITEMS) out[item.id] = item.defaultPlacement;
  return out;
}

function loadSidebarNavPrefs() {
  const defaults = getDefaultSidebarNavPrefs();
  try {
    const raw = JSON.parse(localStorage.getItem(SIDEBAR_NAV_STORAGE_KEY) || "null");
    if (!raw || typeof raw !== "object") return defaults;
    for (const item of SIDEBAR_NAV_ITEMS) {
      const val = raw[item.id];
      if (val === "primary" || val === "more" || val === "hidden") {
        defaults[item.id] = val;
      }
    }
  } catch {}
  return defaults;
}

function saveSidebarNavPrefs(prefs) {
  try { localStorage.setItem(SIDEBAR_NAV_STORAGE_KEY, JSON.stringify(prefs)); } catch {}
}

function applySidebarNavLayout() {
  const prefs = loadSidebarNavPrefs();
  const moreItemsEl = $("side-more-items");
  const moreSepEl = $("side-more-sep");
  if (moreItemsEl) moreItemsEl.replaceChildren();

  let moreCount = 0;
  for (const item of SIDEBAR_NAV_ITEMS) {
    const placement = prefs[item.id] || item.defaultPlacement;
    const primaryBtn = $(item.primaryBtnId);
    if (primaryBtn) primaryBtn.hidden = placement !== "primary";
    if (item.id === "projects" && placement !== "primary") {
      const drawer = $("projects-drawer");
      if (drawer) drawer.hidden = true;
      primaryBtn?.setAttribute("aria-expanded", "false");
    }
    if (placement === "more" && moreItemsEl) {
      moreCount += 1;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "menuitem";
      btn.id = `more-item-${item.id}`;
      btn.innerHTML = `${item.icon}<span>${item.label}</span>`;
      btn.addEventListener("click", () => {
        setSideMoreMenuOpen(false);
        item.action();
      });
      moreItemsEl.append(btn);
    }
  }
  if (moreSepEl) moreSepEl.hidden = moreCount === 0;
}

function positionSideMoreMenu() {
  const menu = $("side-more-menu");
  const btn = $("side-more-btn");
  if (!menu || !btn || menu.hidden) return;
  const rect = btn.getBoundingClientRect();
  const mw = menu.offsetWidth || 232;
  const mh = menu.offsetHeight || 180;
  let left;
  let top;
  if (window.innerWidth > 768) {
    left = Math.min(rect.right + 8, window.innerWidth - mw - 12);
    top = Math.max(12, Math.min(rect.top, window.innerHeight - mh - 12));
  } else {
    left = Math.max(12, Math.min(rect.left + 12, window.innerWidth - mw - 12));
    top = Math.max(12, Math.min(rect.bottom + 6, window.innerHeight - mh - 12));
  }
  menu.style.left = `${Math.round(left)}px`;
  menu.style.top = `${Math.round(top)}px`;
}

function _onSideMoreViewportChange() {
  positionSideMoreMenu();
}

function setSideMoreMenuOpen(open, restoreFocus = false) {
  const menu = $("side-more-menu");
  const btn = $("side-more-btn");
  if (!menu || !btn) return;
  if (open) {
    if (menu.parentElement !== document.body) {
      document.body.appendChild(menu);
    }
    applySidebarNavLayout();
    menu.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    positionSideMoreMenu();
    window.addEventListener("resize", _onSideMoreViewportChange);
    window.addEventListener("scroll", _onSideMoreViewportChange, true);
    const firstItem = menu.querySelector('button[role="menuitem"]');
    firstItem?.focus({ preventScroll: true });
  } else {
    menu.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    window.removeEventListener("resize", _onSideMoreViewportChange);
    window.removeEventListener("scroll", _onSideMoreViewportChange, true);
    if (restoreFocus) btn.focus();
  }
}

function openCustomizeSidebarDialog() {
  const dlg = $("customize-sidebar-dialog");
  const list = $("customize-sidebar-list");
  if (!dlg || !list) return;
  const renderRows = () => {
    const prefs = loadSidebarNavPrefs();
    list.replaceChildren();
    for (const item of SIDEBAR_NAV_ITEMS) {
      const current = prefs[item.id] || item.defaultPlacement;
      const row = document.createElement("div");
      row.className = "customize-sidebar-row";
      const labelWrap = document.createElement("div");
      labelWrap.className = "customize-sidebar-label";
      labelWrap.innerHTML = `${item.icon}<span>${item.label}</span>`;
      const seg = document.createElement("div");
      seg.className = "customize-sidebar-seg";
      seg.setAttribute("role", "group");
      seg.setAttribute("aria-label", `${item.label} placement`);
      for (const [optVal, optLabel] of [["primary", "Sidebar"], ["more", "More"], ["hidden", "Hidden"]]) {
        const optBtn = document.createElement("button");
        optBtn.type = "button";
        optBtn.className = `customize-seg-btn${current === optVal ? " is-active" : ""}`;
        optBtn.textContent = optLabel;
        optBtn.setAttribute("aria-pressed", String(current === optVal));
        optBtn.addEventListener("click", () => {
          const next = loadSidebarNavPrefs();
          next[item.id] = optVal;
          saveSidebarNavPrefs(next);
          applySidebarNavLayout();
          renderRows();
        });
        seg.append(optBtn);
      }
      row.append(labelWrap, seg);
      list.append(row);
    }
  };
  renderRows();
  if (!dlg.open) dlg.showModal();
}

$("customize-sidebar-reset")?.addEventListener("click", () => {
  saveSidebarNavPrefs(getDefaultSidebarNavPrefs());
  applySidebarNavLayout();
  openCustomizeSidebarDialog();
});

$("customize-sidebar-done")?.addEventListener("click", () => {
  $("customize-sidebar-dialog")?.close();
});

$("side-workspace-btn")?.addEventListener("click", () => openWorkspaceModal());
$("side-images-btn")?.addEventListener("click", () => {
  if (typeof newChat === "function" && state.selected) newChat();
  input.value = "Generate an image of ";
  resizeInput();
  updateControls();
  input.focus({ preventScroll: true });
});
$("side-research-btn")?.addEventListener("click", () => {
  if (typeof newChat === "function" && state.selected) newChat();
  input.value = "Research in depth: ";
  resizeInput();
  updateControls();
  input.focus({ preventScroll: true });
});

$("side-more-menu")?.addEventListener("keydown", e => {
  const items = [...$("side-more-menu").querySelectorAll('button[role="menuitem"]')];
  if (!items.length) return;
  const idx = items.indexOf(document.activeElement);
  if (e.key === "ArrowDown") {
    e.preventDefault();
    items[(idx + 1) % items.length].focus();
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    items[(idx - 1 + items.length) % items.length].focus();
  } else if (e.key === "Home") {
    e.preventDefault();
    items[0].focus();
  } else if (e.key === "End") {
    e.preventDefault();
    items[items.length - 1].focus();
  }
});

applySidebarNavLayout();

function setConvTitleMenuOpen(open, restoreFocus = false) {
  const menu = $("conv-title-menu");
  const btn = $("conv-header-btn");
  const sub = $("ctm-project-submenu");
  if (!menu || !btn) return;
  menu.hidden = !open;
  if (!open && sub) sub.hidden = true;
  btn.setAttribute("aria-expanded", String(open));
  if (!open && restoreFocus) btn.focus();
}

async function _populateCtmProjectSubmenu() {
  const sub = $("ctm-project-submenu");
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!sub || !activeChat) return;
  const projects = await api("/api/projects").catch(() => state.projects || []);
  state.projects = projects;
  sub.replaceChildren();
  if (!projects.length) {
    const empty = document.createElement("button");
    empty.type = "button";
    empty.disabled = true;
    empty.textContent = "No projects yet";
    sub.append(empty);
    return;
  }
  for (const p of projects) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "menuitem";
    btn.textContent = p.name + (p.id === activeChat.project_id ? " ✓" : "");
    btn.addEventListener("click", async e => {
      e.stopPropagation();
      setConvTitleMenuOpen(false);
      await api("/api/chats/" + activeChat.id, json("PATCH", { project_id: p.id }));
      await refresh();
      status(`Moved to ${p.name}.`);
    });
    sub.append(btn);
  }
}

$("brand-search-btn")?.addEventListener("click", () => {
  openSearchDialog();
});

$("side-more-btn")?.addEventListener("click", e => {
  e.stopPropagation();
  const menu = $("side-more-menu");
  if (!menu) return;
  setConvTitleMenuOpen(false);
  setSideMoreMenuOpen(menu.hidden);
});

$("more-customize")?.addEventListener("click", () => {
  setSideMoreMenuOpen(false);
  openCustomizeSidebarDialog();
});

$("conv-header-btn")?.addEventListener("click", e => {
  e.stopPropagation();
  const menu = $("conv-title-menu");
  if (!menu) return;
  setConvTitleMenuOpen(menu.hidden);
});

$("ctm-pin")?.addEventListener("click", async () => {
  setConvTitleMenuOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  await api("/api/chats/" + activeChat.id, json("PATCH", { pinned: !activeChat.pinned }));
  await refresh();
});

$("ctm-rename")?.addEventListener("click", async () => {
  setConvTitleMenuOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  const next = window.prompt("Rename conversation", activeChat.title || "New chat");
  if (next && next.trim()) {
    await api("/api/chats/" + activeChat.id, json("PATCH", { title: next.trim() }));
    await refresh();
  }
});

$("ctm-share")?.addEventListener("click", () => {
  setConvTitleMenuOpen(false);
  $("share-chat-btn")?.click();
});

$("ctm-copy-link")?.addEventListener("click", async () => {
  setConvTitleMenuOpen(false);
  const url = state.selected ? `${window.location.origin}/c/${encodeURIComponent(state.selected)}` : window.location.href;
  await copyText(url);
});

$("ctm-open-project")?.addEventListener("click", () => {
  setConvTitleMenuOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat?.project_id) return;
  const drawer = $("projects-drawer");
  if (drawer) drawer.hidden = false;
  $("side-projects-toggle")?.setAttribute("aria-expanded", "true");
  state.activeProjectId = activeChat.project_id;
  try { window.history.pushState({ view: "project" }, "", `/projects/${encodeURIComponent(activeChat.project_id)}`); } catch {}
});

$("ctm-move")?.addEventListener("click", async e => {
  e.stopPropagation();
  const sub = $("ctm-project-submenu");
  if (!sub) return;
  if (sub.hidden) {
    await _populateCtmProjectSubmenu();
    sub.hidden = false;
    $("ctm-move")?.setAttribute("aria-expanded", "true");
  } else {
    sub.hidden = true;
    $("ctm-move")?.setAttribute("aria-expanded", "false");
  }
});

$("ctm-remove-project")?.addEventListener("click", async () => {
  setConvTitleMenuOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  await api("/api/chats/" + activeChat.id, json("PATCH", { project_id: "" }));
  await refresh();
  status("Removed from project.");
});

$("ctm-archive")?.addEventListener("click", async () => {
  setConvTitleMenuOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  await api("/api/chats/" + activeChat.id, json("PATCH", { archived: true }));
  newChat();
  await refresh();
  status("Conversation archived.");
});

$("ctm-delete")?.addEventListener("click", () => {
  setConvTitleMenuOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (activeChat) openDeleteChatDialog(activeChat, $("conv-header-btn"));
});

document.addEventListener("click", e => {
  const mMenu = $("side-more-menu");
  const mBtn = $("side-more-btn");
  if (mMenu && !mMenu.hidden && !mMenu.contains(e.target) && !mBtn?.contains(e.target)) {
    setSideMoreMenuOpen(false);
  }
  const cMenu = $("conv-title-menu");
  const cBtn = $("conv-header-btn");
  if (cMenu && !cMenu.hidden && !cMenu.contains(e.target) && !cBtn?.contains(e.target)) {
    setConvTitleMenuOpen(false);
  }
});

document.addEventListener("keydown", e => {
  if (e.key === "Escape") {
    if ($("side-more-menu") && !$("side-more-menu").hidden) setSideMoreMenuOpen(false, true);
    if ($("conv-title-menu") && !$("conv-title-menu").hidden) setConvTitleMenuOpen(false, true);
  }
});

$("backdrop")?.addEventListener("click", () => setSidebar(false));

document.addEventListener("keydown", event => {
  if (event.isComposing || event.defaultPrevented) return;
  if (event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey &&
      event.key.toLowerCase() === "n" && $("settings-page")?.hidden &&
      !document.querySelector("dialog[open]") && !state.busy && !state.temporaryChat &&
      !attachment && !state.attachedResources?.length) {
    event.preventDefault();
    if (!event.repeat) newChat();
    return;
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    openSearchDialog();
    return;
  }
  if (event.key === "Escape") {
    const acctMenu = $("account-menu");
    if (acctMenu && !acctMenu.hidden) {
      acctMenu.hidden = true;
      $("account-menu-btn")?.setAttribute("aria-expanded", "false");
      $("account-menu-btn")?.focus();
      return;
    }
    if (activeMenu || !$("connection-popover")?.hidden || openStatsAnchor) {
      closeFloatingMenus();
      return;
    }
    if ($("settings-page")?.hidden && $("sidebar").classList.contains("open")) {
      setSidebar(false);
    }
  }
});

let mentionCatalogLoaded = false;
let mentionActiveIndex = 0;
let mentionMatches = [];
let mentionRange = null;

async function _ensureMentionCatalog() {
  if (mentionCatalogLoaded) return;
  mentionCatalogLoaded = true;
  try {
    const [connRes, plugRes, skillRes] = await Promise.allSettled([
      api("/api/connectors"),
      api("/api/plugins"),
      api("/api/skills"),
    ]);
    if (connRes.status === "fulfilled" && Array.isArray(connRes.value?.connectors)) cachedConnectors = connRes.value.connectors;
    if (plugRes.status === "fulfilled") {
      if (Array.isArray(plugRes.value?.plugins)) cachedUserPlugins = plugRes.value.plugins;
      if (Array.isArray(plugRes.value?.mcp_servers)) cachedMcpServers = plugRes.value.mcp_servers;
    }
    if (skillRes.status === "fulfilled" && Array.isArray(skillRes.value?.skills)) cachedUserSkills = skillRes.value.skills;
  } catch {}
}

function _closeMentionPopover() {
  const pop = $("mention-popover");
  if (pop) { pop.hidden = true; pop.replaceChildren(); }
  mentionMatches = [];
  mentionRange = null;
  mentionActiveIndex = 0;
}

function _selectMentionItem(item) {
  if (!item || !mentionRange) return _closeMentionPopover();
  const val = input.value;
  const label = /\s/.test(item.name) ? `@"${item.name}" ` : `@${item.name} `;
  const next = val.slice(0, mentionRange.start) + label + val.slice(mentionRange.end);
  input.value = next;
  const pos = mentionRange.start + label.length;
  input.setSelectionRange(pos, pos);
  _closeMentionPopover();
  resizeInput();
  updateControls();
  input.focus();
}

async function _updateMentionPopover() {
  const pop = $("mention-popover");
  if (!pop || !input) return;
  const caret = input.selectionStart ?? input.value.length;
  const before = input.value.slice(0, caret);
  const m = before.match(/(?:^|\s)@([A-Za-z0-9_.\- ]{0,40})$/);
  if (!m) return _closeMentionPopover();

  await _ensureMentionCatalog();
  const q = (m[1] || "").trim().toLowerCase();
  const atStart = before.lastIndexOf("@");
  mentionRange = { start: atStart, end: caret };

  const items = [];
  for (const sk of (cachedUserSkills || [])) {
    if (!sk.enabled) continue;
    items.push({ kind: "Skill", name: sk.name, desc: sk.description || "SKILL.md workflow", icon: "sparkles" });
  }
  for (const c of (cachedConnectors || [])) {
    if (!c.connected) continue;
    items.push({ kind: "Connected", name: c.name || c.provider, desc: c.description || "Connected integration", icon: c.provider });
  }
  for (const p of (cachedUserPlugins || [])) {
    if (!p.enabled) continue;
    items.push({ kind: "Plugin", name: p.name, desc: p.description || "Custom plugin", icon: "plugin" });
  }
  for (const s of (cachedMcpServers || [])) {
    if (!s.enabled) continue;
    items.push({ kind: "MCP", name: s.name, desc: `${(s.tools || []).length} tool(s)`, icon: "mcp" });
  }

  mentionMatches = items.filter(it => !q || it.name.toLowerCase().includes(q) || it.desc.toLowerCase().includes(q)).slice(0, 8);
  if (!mentionMatches.length) return _closeMentionPopover();

  mentionActiveIndex = Math.min(mentionActiveIndex, mentionMatches.length - 1);
  pop.replaceChildren();
  const lbl = document.createElement("div");
  lbl.className = "mention-section-label";
  lbl.textContent = "Skills & Integrations";
  pop.append(lbl);
  mentionMatches.forEach((it, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "option";
    btn.className = "mention-item" + (idx === mentionActiveIndex ? " is-active" : "");
    btn.setAttribute("aria-selected", String(idx === mentionActiveIndex));
    const icon = document.createElement("span");
    icon.className = "mention-item-icon";
    icon.innerHTML = it.kind === "Connected" ? _pluginIconHtml(it.icon) : '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3z"/></svg>';
    const meta = document.createElement("div");
    meta.className = "mention-item-meta";
    const title = document.createElement("div");
    title.className = "mention-item-title";
    title.textContent = it.name;
    const kind = document.createElement("span");
    kind.className = "mention-item-kind";
    kind.textContent = it.kind;
    title.append(kind);
    const desc = document.createElement("div");
    desc.className = "mention-item-desc";
    desc.textContent = it.desc;
    meta.append(title, desc);
    btn.append(icon, meta);
    btn.addEventListener("mousedown", e => {
      e.preventDefault();
      _selectMentionItem(it);
    });
    pop.append(btn);
  });
  pop.hidden = false;
}

input.addEventListener("keydown", event => {
  const pop = $("mention-popover");
  if (pop && !pop.hidden && mentionMatches.length) {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      mentionActiveIndex = (mentionActiveIndex + 1) % mentionMatches.length;
      _updateMentionPopover();
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      mentionActiveIndex = (mentionActiveIndex - 1 + mentionMatches.length) % mentionMatches.length;
      _updateMentionPopover();
      return;
    }
    if (event.key === "Tab" || (event.key === "Enter" && !event.shiftKey)) {
      event.preventDefault();
      _selectMentionItem(mentionMatches[mentionActiveIndex]);
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      _closeMentionPopover();
      return;
    }
  }
  if (event.key === "Backspace" && state.selectedCapability && !input.value && input.selectionStart === 0 && input.selectionEnd === 0) {
    event.preventDefault();
    clearComposerCapability();
    return;
  }
  if (event.key === "Enter" && ($("enter-mode").value === "enter" || event.ctrlKey || event.metaKey) && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

input.addEventListener("input", () => {
  if (input.value === "\n") input.value = "";
  resizeInput();
  updateControls();
  _updateMentionPopover();
});

document.querySelectorAll("[data-prompt]").forEach(el => el.addEventListener("click", () => {
  if (state.busy) return;
  input.value = el.dataset.prompt;
  resizeInput();
  updateControls();
  input.focus({ preventScroll: true });
}));

$("theme").addEventListener("click", () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
$("model").addEventListener("change", () => {
  const key = efforts.find(k => state.effortModels?.[k] === $("model").value);
  if (key) selectEffort(key === "instant" ? key : state.modelPreference.previous);
  syncIndicators();
  updateControls();
});



$("refresh-models")?.addEventListener("click", async () => {
  try {
    await loadModels();
    status(state.chatModels.length + " approved model(s) installed.");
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
  if (!input) return;
  const composer = $("composer");
  const val = input.value || "";
  const minH = 24;
  const maxH = 200;
  const wasMultiline = Boolean(composer?.classList.contains("is-multiline"));
  input.style.height = "auto";
  const sh = input.scrollHeight;
  let isMultiline = val.includes("\n") || sh > 34;
  // Prevent single-row <-> multiline oscillation when text wraps only at the narrower single-row width.
  if (!isMultiline && wasMultiline && val) {
    const row = composer?.querySelector(".composer-row");
    const plusEl = composer?.querySelector(".plus-menu-anchor");
    const controlsEl = composer?.querySelector(".composer-controls");
    const narrowWidth = (row?.clientWidth || 0) - (plusEl ? plusEl.offsetWidth + 8 : 0) - (controlsEl ? controlsEl.offsetWidth + 8 : 0);
    if (narrowWidth > 0 && narrowWidth < input.clientWidth) {
      input.style.width = narrowWidth + "px";
      isMultiline = input.scrollHeight > 34;
      input.style.width = "";
    }
  }
  composer?.classList.toggle("is-multiline", isMultiline);
  const finalSh = isMultiline !== wasMultiline ? input.scrollHeight : sh;
  const nextHeight = val ? Math.max(minH, Math.min(maxH, finalSh)) : minH;
  input.style.height = nextHeight + "px";
  input.style.overflowY = finalSh > maxH ? "auto" : "hidden";
}
input.addEventListener("input", resizeInput);
window.addEventListener("resize", resizeInput, {passive:true});

$("appearance").onchange = () => applyTheme($("appearance").value);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if ($("appearance").value === "system") applyTheme("system");
});

function updateProfile() {
  const name = $("display-name")?.value?.trim() || "";
  const personalize = $("pref-personalize") ? $("pref-personalize").checked : true;
  const hr = new Date().getHours();
  const tod = hr < 12 ? "Good morning" : hr < 17 ? "Good afternoon" : "Good evening";
  $("greeting").textContent = (personalize && name) ? `${tod}, ${name}.` : "What can I help with?";
  $("profile").textContent = name || "My workspace";
  $("avatar").textContent = Array.from(name)[0]?.toUpperCase() || "T";
}

for (const id of ["display-name", "enter-mode", "pref-language", "pref-length", "pref-instructions"]) {
  const el = $(id);
  if (!el) continue;
  try { el.value = localStorage.getItem("ai-app-" + id) ?? el.value; } catch {}
  el.addEventListener("change", () => {
    try { localStorage.setItem("ai-app-" + id, el.value); } catch {}
    updateProfile();
  });
}

for (const id of ["pref-personalize", "pref-memory", "pref-web-search"]) {
  const el = $(id);
  if (!el) continue;
  try {
    const v = localStorage.getItem("ai-app-" + id);
    if (v !== null) el.checked = v === "true";
  } catch {}
  el.addEventListener("change", () => {
    try { localStorage.setItem("ai-app-" + id, String(el.checked)); } catch {}
    updateProfile();
  });
}

updateProfile();
syncWelcomeState();

const memoryScope = () => $("memory-scope")?.value || null;
const memoryQuery = id => id ? "?project_id=" + encodeURIComponent(id) : "";
let memoryLoad = 0;
function filterMemories() {
  const query = $("memory-filter").value.trim().normalize().toLocaleLowerCase();
  const rows = $("memory-list").querySelectorAll(".memory-item");
  let count = 0;
  for (const row of rows) {
    row.hidden = !row.firstElementChild.textContent.normalize().toLocaleLowerCase().includes(query);
    if (!row.hidden) count++;
  }
  $("memory-filter-status").textContent = query && rows.length
    ? (count ? count + " of " + rows.length + " memories" : "No matching memories here.") : "";
}
$("memory-filter")?.addEventListener("input",filterMemories);
async function loadMemoriesUI() {
  const list = $("memory-list"), scope = $("memory-scope");
  if (!list || !scope) return;
  const seq = ++memoryLoad;
  const project = memoryScope();
  $("memory-filter-status").textContent = "";
  list.textContent = "Loading…";
  try {
    const [items, projects] = await Promise.all([api("/api/memories" + memoryQuery(project)), api("/api/projects")]);
    if (seq !== memoryLoad) return;
    scope.replaceChildren(new Option("Personal", ""), ...projects.map(p => new Option(p.name, p.id)));
    scope.value = project || "";
    if (project !== memoryScope()) return loadMemoriesUI();
    list.replaceChildren();
    if (!items.length) list.textContent = "No memories saved here.";
    for (const item of items) {
      const row = document.createElement("div");
      row.className = "memory-item";
      const txt = document.createElement("span");
      txt.textContent = (item.category === "instruction" ? "Instruction · " : "") + item.content;
      const url = "/api/memories/" + encodeURIComponent(item.id);
      const edit = makeActionBtn("Edit", "Edit memory", async () => {
        const content = window.prompt("Edit saved memory", item.content)?.trim();
        if (!content || content === item.content) return;
        try {
          await api(url, json("PATCH", {project_id:project, original:item.content, content}));
          await loadMemoriesUI();
        } catch (e) { status(e.message, true); }
      });
      const del = makeActionBtn("Delete", "Delete memory", async () => {
        try {
          await api(url + memoryQuery(project), {method:"DELETE"});
          await loadMemoriesUI();
        } catch (e) { status(e.message, true); }
      });
      row.append(txt, edit, del);
      list.append(row);
    }
    filterMemories();
  } catch {
    if (seq === memoryLoad) list.textContent = "Unable to load memories.";
  }
}
$("memory-scope")?.addEventListener("change", () => {
  $("memory-filter").value = "";
  loadMemoriesUI();
});
$("memory-add")?.addEventListener("click", async () => {
  const content = window.prompt("What should ThinkFrame remember in this scope?")?.trim();
  if (!content) return;
  try {
    await api("/api/memories", json("POST", {content, project_id:memoryScope()}));
    $("memory-filter").value = "";
    await loadMemoriesUI();
  } catch (e) { status(e.message, true); }
});

async function loadSettingsDiagnostics() {
  const box = $("settings-diagnostics");
  if (!box) return;
  try {
    const [tel, diag] = await Promise.all([
      fetch("/api/telemetry").then(r => r.json()),
      fetch("/api/diagnostics").then(r => r.json()),
    ]);
    const hw = tel.hardware || {};
    const inf = tel.inference || {};
    box.textContent = [
      `Engine: ${inf.engine || "llama.cpp (CUDA)"} (${inf.status || "stopped"})`,
      `Model: ${inf.active_model || "Not loaded"} (${inf.gpu_layers_loaded || 0} GPU layers · ${inf.context_length || 8192} ctx · KV ${inf.kv_type || diag.kv_type || "q8_0"})`,
      `Intent / Reasoning: ${diag.intent || inf.last_intent || "auto"} · ${diag.reasoning_effort || inf.last_reasoning_effort || "auto"} · Retries: ${diag.retry_count ?? inf.last_retry_count ?? 0}`,
      `Timing: Context prep ${diag.context_prep_ms ?? inf.last_context_prep_ms ?? 0} ms | Model load ${diag.model_load_ms ?? inf.load_time_ms ?? 0} ms | TTFT ${diag.ttft_ms ?? inf.last_ttft_ms ?? 0} ms | Total ${diag.total_duration_ms ?? inf.last_duration_ms ?? 0} ms`,
      `Tokens & Speed: In ${diag.prompt_tokens ?? inf.last_prompt_tokens ?? 0} | Out ${diag.generated_tokens ?? inf.last_generated_tokens ?? 0} | ${diag.gen_tps ?? inf.last_gen_tps ?? 0} tok/s | Finish: ${diag.completion_reason || inf.last_finish_reason || "stop"}`,
      `GPU: ${hw.gpu_name || "N/A"} (${diag.gpu_vram_used_mb || 0} / ${diag.gpu_vram_total_mb || 0} MB VRAM, ${diag.gpu_utilization_pct || 0}% util)`,
      `RAM / CPU: ${diag.ram_used_mb || 0} / ${diag.ram_total_mb || 0} MB RAM | ${hw.cpu_utilization_pct || 0}% CPU | Stage: ${diag.current_stage || "idle"}`,
    ].join("\n");
  } catch {
    box.textContent = "Diagnostics unavailable.";
  }
}

async function loadModelsSettingsUI() {
  const box = $("models-list");
  if (!box) return;
  try {
    const [mData, tel] = await Promise.all([
      api("/api/models", {cache:"no-store"}),
      api("/api/telemetry").catch(() => ({})),
    ]);
    const inf = tel.inference || {};
    const models = mData.models || [];
    const loaded = mData.loaded_models || [];
    const lines = [
      `Active Engine: ${inf.engine || "llama.cpp (CUDA)"} (${inf.status || "stopped"})`,
      `Active Model: ${loaded[0] || "None loaded"}`,
      `Context Window: ${inf.context_length || 4096} tokens · GPU Layers: ${inf.gpu_layers_loaded || 0}`,
      "Selected model: " + (state.modelPreference.model || "Choose an installed model"),
      "Effort: " + state.modelPreference.choice,
      "Manual selection: " + (selectionCapabilities(mData).compatible ? "Supported" : "Backend update required"),
      "",
      `Installed GGUF Models (${models.length}):`,
      ...(models.length ? models.map(m => `• ${m}${loaded.includes(m) ? " [Loaded]" : ""}`) : ["• No local GGUF models found"]),
    ];
    box.textContent = lines.join("\n");
  } catch {
    box.textContent = "Unable to load model inventory.";
  }
}

const _SETTINGS_TAB_ALIASES = {
  privacy: "data-controls",
  about: "account",
};

const _SETTINGS_SEARCH_INDEX = [
  { tab: "account", title: "Name & Display Profile", cat: "Account", keys: "name profile avatar account" },
  { tab: "account", title: "Developer mode", cat: "Account", keys: "developer mode diagnostics models" },
  { tab: "general", title: "Preferred response language", cat: "App", keys: "language tamil english tanglish" },
  { tab: "general", title: "Send behavior", cat: "App", keys: "enter send ctrl key" },
  { tab: "general", title: "Live web search", cat: "App", keys: "web search internet" },
  { tab: "appearance", title: "Theme", cat: "Appearance", keys: "theme dark light system" },
  { tab: "appearance", title: "Text size", cat: "Appearance", keys: "font text size" },
  { tab: "voice", title: "Local voice transcription", cat: "Voice", keys: "voice microphone speech" },
  { tab: "personalization", title: "Personalized greeting", cat: "Personalization", keys: "greeting name" },
  { tab: "personalization", title: "Response length", cat: "Personalization", keys: "concise detailed length" },
  { tab: "personalization", title: "Custom instructions", cat: "Personalization", keys: "custom instructions prompt" },
  { tab: "personalization", title: "Saved memories", cat: "Personalization", keys: "memory memories clear" },
  { tab: "keyboard", title: "Keyboard shortcuts", cat: "Keyboard", keys: "shortcuts ctrl k shift enter escape" },
  { tab: "archived-chats", title: "Archived chats", cat: "Data & Privacy", keys: "archived unarchive delete" },
  { tab: "storage", title: "ThinkFrame storage", cat: "Data & Privacy", keys: "storage files documents images" },
  { tab: "data-controls", title: "Export conversation", cat: "Data & Privacy", keys: "export json data privacy" },
  { tab: "integrations", title: "Plugins", cat: "Plugins", keys: "plugins apps github google drive figma vercel gitlab notion" },
];

function _activateSettingsTab(rawTab, opts = {}) {
  const target = _SETTINGS_TAB_ALIASES[rawTab] || rawTab || "general";
  document.querySelectorAll(".stab").forEach(b => {
    const active = b.dataset.stab === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".stab-panel").forEach(p => {
    p.hidden = p.dataset.panel !== target;
  });
  if (!opts.skipPush) {
    try {
      const url = `/settings/${encodeURIComponent(target)}`;
      if (window.location.pathname !== url) window.history.pushState({ view: "settings", tab: target }, "", url);
    } catch {}
  }
  if (target === "personalization") loadMemoriesUI();
  if (target === "integrations") loadIntegrationsUI();
  if (target === "archived-chats") loadSettingsArchivedChats();
  if (target === "storage") loadSettingsStorage();
  if (target === "developer") {
    loadModelsSettingsUI();
    loadSettingsDiagnostics();
    loadDeveloperConnectorConfigs();
  }
}

async function loadSettingsArchivedChats() {
  const box = $("settings-archived-list");
  if (!box) return;
  box.textContent = "Loading…";
  try {
    const list = await archivedChats();
    box.replaceChildren();
    if (!list.length) { box.textContent = "No archived conversations."; return; }
    for (const c of list) {
      const row = document.createElement("div");
      row.className = "settings-row";
      const info = document.createElement("div");
      info.className = "settings-row-info";
      info.textContent = displayChatTitle(c.title) || "New chat";
      const ctrl = document.createElement("div");
      ctrl.className = "settings-row-control";
      const unBtn = document.createElement("button");
      unBtn.type = "button";
      unBtn.className = "action-btn";
      unBtn.textContent = "Unarchive";
      unBtn.addEventListener("click", async () => {
        await api(`/api/chats/${c.id}`, json("PATCH", { archived: false }));
        await refresh();
        loadSettingsArchivedChats();
        showToast("Conversation unarchived");
      });
      ctrl.append(unBtn);
      row.append(info, ctrl);
      box.append(row);
    }
  } catch {
    box.textContent = "Unable to load archived chats.";
  }
}

let storageLoad = 0;
async function loadSettingsStorage() {
  const box = $("settings-storage-list");
  if (!box) return;
  const load = ++storageLoad;
  box.textContent = "Loading…";
  try {
    const items = await api("/api/library");
    if (load !== storageLoad) return;
    if (!Array.isArray(items)) throw new TypeError("Invalid storage response");
    box.replaceChildren();
    if (!items?.length) { box.textContent = "No uploaded documents or generated files."; return; }
    for (const item of items) {
      const row = document.createElement("div");
      row.className = "settings-row";
      const info = document.createElement("div");
      info.className = "settings-row-info";
      const title = document.createElement("div"), kind = document.createElement("div");
      title.className = "settings-row-title";
      title.textContent = item.name || item.title || item.filename || "File";
      kind.className = "settings-row-desc";
      kind.textContent = item.kind || "file";
      info.append(title, kind);
      row.append(info);
      box.append(row);
    }
  } catch (error) {
    if (load !== storageLoad) return;
    box.textContent = [401, 403].includes(error.httpStatus) ? "Access to storage was denied. " :
      error instanceof TypeError && error.message === "Invalid storage response" ? "Unexpected storage response. " :
      "Unable to load storage items. ";
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "action-btn";
    retry.textContent = "Retry";
    retry.onclick = loadSettingsStorage;
    box.append(retry);
  }
}

document.querySelectorAll(".stab").forEach(btn => {
  btn.addEventListener("click", () => _activateSettingsTab(btn.dataset.stab));
});

$("settings-back-btn")?.addEventListener("click", () => closeSettingsPage());

$("settings-search-input")?.addEventListener("input", e => {
  const q = (e.target.value || "").trim().toLowerCase();
  const resBox = $("settings-search-results");
  if (!resBox) return;
  if (!q) { resBox.hidden = true; resBox.replaceChildren(); return; }
  const hits = _SETTINGS_SEARCH_INDEX.filter(item =>
    item.title.toLowerCase().includes(q) || item.cat.toLowerCase().includes(q) || item.keys.includes(q)
  );
  resBox.replaceChildren();
  if (!hits.length) {
    resBox.hidden = true;
    return;
  }
  for (const h of hits.slice(0, 8)) {
    const btn = document.createElement("button");
    btn.type = "button";
    const caption = document.createElement("span"), category = document.createElement("small");
    caption.textContent = h.title;
    category.textContent = h.cat;
    btn.append(caption, category);
    btn.addEventListener("click", () => {
      resBox.hidden = true;
      e.target.value = "";
      _activateSettingsTab(h.tab);
    });
    resBox.append(btn);
  }
  resBox.hidden = false;
});

$("settings-search-input")?.addEventListener("keydown", e => {
  if (e.key === "Escape") {
    e.target.value = "";
    if ($("settings-search-results")) $("settings-search-results").hidden = true;
  }
});

$("models-refresh-btn")?.addEventListener("click", async () => {
  await loadModels().catch(() => {});
  await loadModelsSettingsUI();
  status("Model list refreshed.");
});

$("models-load-btn")?.addEventListener("click", async () => {
  try {
    if (state.busy) return status("Wait for the active response before loading a model.", true);
    const problem = selectionProblem(state.modelPreference.choice);
    if (problem) {
      state.modelWarning = problem;
      return status(problem, true);
    }
    const selected = state.modelPreference.model;
    await api("/api/engine/start", json("POST", selected === "auto" ? {} : {model_name:selected}));
    await loadModels();
    await loadModelsSettingsUI();
    status("Local model engine started.");
  } catch (e) {
    status(e.message || "Failed to start model engine.", true);
  }
});

$("models-unload-btn")?.addEventListener("click", async () => {
  try {
    await api("/api/engine/stop", json("POST", {}));
    await loadModels().catch(() => {});
    await loadModelsSettingsUI();
    status("Model unloaded.");
  } catch (e) {
    status(e.message || "Failed to unload model.", true);
  }
});

$("clear-memories-btn")?.addEventListener("click", async () => {
  if (!(await showConfirmDialog({ title: "Clear memories?", message: "Clear all memories in the selected scope?", confirmLabel: "Clear memories", danger: true }))) return;
  try {
    await api("/api/memories" + memoryQuery(memoryScope()), {method:"DELETE"});
    await loadMemoriesUI();
  } catch (e) { status(e.message, true); }
});

$("settings-refresh-diag")?.addEventListener("click", loadSettingsDiagnostics);

$("export-all-btn")?.addEventListener("click", async () => {
  if (!state.selected) { status("Open a conversation to export."); return; }
  const chat = await api("/api/chats/" + state.selected);
  const blob = new Blob([JSON.stringify(chat, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = (chat.title || "conversation").replace(/[^\w.-]+/g, "_") + ".json";
  a.click();
  URL.revokeObjectURL(a.href);
});

function closeSettingsPage(opts = {}) {
  const page = $("settings-page");
  const shell = $("shell");
  if (!page || page.hidden) return;
  page.hidden = true;
  if (shell) shell.hidden = false;
  if (!opts.skipPush) {
    try {
      const backUrl = state.selected ? `/c/${encodeURIComponent(state.selected)}` : "/";
      window.history.pushState({ view: state.selected ? "chat" : "home", chatId: state.selected || null }, "", backUrl);
    } catch {}
  }
  if (lastModalTrigger && typeof lastModalTrigger.focus === "function") {
    lastModalTrigger.focus();
    lastModalTrigger = null;
  }
}

function openSettingsDialog(tab = "general", opts = {}) {
  lastModalTrigger = document.activeElement;
  closeFloatingMenus();
  const discovered = state.chatModels.length ? state.chatModels.map(formatModelName).join(", ") : "None detected";
  const backendLabel = $("conn-detail-backend")?.textContent || "FastAPI + llama.cpp CUDA";
  if ($("model-summary")) $("model-summary").textContent = backendLabel + " · " + discovered;
  if ($("settings-nav-name")) $("settings-nav-name").textContent = ($("profile")?.textContent || "Personal").trim();
  if ($("settings-nav-avatar")) $("settings-nav-avatar").textContent = ($("avatar")?.textContent || "T").trim();
  if ($("shell")) $("shell").hidden = true;
  if ($("settings-page")) $("settings-page").hidden = false;
  _activateSettingsTab(tab, opts);
}
if ($("settings")) $("settings").onclick = () => openSettingsDialog("general");
syncSidebar();
let attachment = null, fileVersion = 0;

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

let imgViewerZoom = 1;
let imgViewerGallery = [];
let imgViewerIndex = 0;

function _showViewerEntry(idx) {
  if (!imgViewerGallery.length) return;
  imgViewerIndex = (idx + imgViewerGallery.length) % imgViewerGallery.length;
  const entry = imgViewerGallery[imgViewerIndex];
  const img = $("img-viewer-img");
  const title = $("img-viewer-title");
  const dl = $("img-viewer-download");
  imgViewerZoom = 1;
  if (img) {
    img.src = entry.src;
    img.alt = entry.name || "Image";
    img.style.transform = "scale(1)";
  }
  if (title) title.textContent = imgViewerGallery.length > 1 ? `${entry.name || "Image"} (${imgViewerIndex + 1}/${imgViewerGallery.length})` : (entry.name || "Image preview");
  if (dl) {
    dl.href = entry.src;
    dl.download = entry.name || "image.jpg";
  }
}

function openImageViewer(src, name = "Image preview") {
  const dlg = $("image-viewer-dialog");
  const img = $("img-viewer-img");
  if (!dlg || !img) return;
  const allImgs = [...messages.querySelectorAll("img.msg-attachment-img")].map(el => ({ src: el.src, name: el.alt || "Image" }));
  if (allImgs.length > 1 && allImgs.some(x => x.src === src)) {
    imgViewerGallery = allImgs;
    const found = allImgs.findIndex(x => x.src === src);
    imgViewerIndex = found >= 0 ? found : 0;
  } else {
    imgViewerGallery = [{ src, name }];
    imgViewerIndex = 0;
  }
  const showNav = imgViewerGallery.length > 1;
  if ($("img-prev")) $("img-prev").hidden = !showNav;
  if ($("img-next")) $("img-next").hidden = !showNav;
  _showViewerEntry(imgViewerIndex);
  if (!dlg.open) dlg.showModal();
}
$("img-prev")?.addEventListener("click", () => _showViewerEntry(imgViewerIndex - 1));
$("img-next")?.addEventListener("click", () => _showViewerEntry(imgViewerIndex + 1));
$("image-viewer-dialog")?.addEventListener("keydown", ev => {
  if (imgViewerGallery.length <= 1) return;
  if (ev.key === "ArrowLeft") _showViewerEntry(imgViewerIndex - 1);
  else if (ev.key === "ArrowRight") _showViewerEntry(imgViewerIndex + 1);
});
$("img-zoom-in")?.addEventListener("click", () => {
  imgViewerZoom = Math.min(4, imgViewerZoom + 0.25);
  if ($("img-viewer-img")) $("img-viewer-img").style.transform = `scale(${imgViewerZoom})`;
});
$("img-zoom-out")?.addEventListener("click", () => {
  imgViewerZoom = Math.max(0.5, imgViewerZoom - 0.25);
  if ($("img-viewer-img")) $("img-viewer-img").style.transform = `scale(${imgViewerZoom})`;
});
$("img-zoom-fit")?.addEventListener("click", () => {
  imgViewerZoom = 1;
  if ($("img-viewer-img")) $("img-viewer-img").style.transform = "scale(1)";
});

function renderTFMAttachment() {
  const preview = $("attachment-preview");
  const nameEl = $("attachment-name");
  $("attachment-bar").hidden = !attachment;
  const isImg = attachment?.kind === "image";
  if (nameEl) {
    nameEl.hidden = Boolean(isImg && !attachment?.files);
    nameEl.textContent = attachment?.files?.map(f => f.name).join(", ") || (attachment?.name || "");
  }
  $("remove-file").hidden = !attachment;
  preview.hidden = !isImg;
  if (preview.hidden) {
    preview.removeAttribute("src");
    preview.onclick = null;
  } else {
    const src = "data:image/jpeg;base64," + attachment.base64;
    preview.src = src;
    preview.onclick = () => openImageViewer(src, attachment.name || "Image");
  }
  updateControls();
}

function clearAttachment() {
  fileVersion++;
  attachmentReading = false;
  attachment = null;
  $("file").value = "";
  renderTFMAttachment();
}

async function processSelectedFile(file, others = []) {
  const version = ++fileVersion;
  if (!file) { clearAttachment(); return; }
  attachment = null;
  attachmentReading = true;
  renderTFMAttachment();
  try {
    if (others.length > 3) throw Error("Choose up to four files.");
    const files = [];
    for (const item of [file, ...others]) {
      let prepared;
      if (/^image\/(png|jpeg|webp)$/i.test(item.type) || /\.(png|jpe?g|webp)$/i.test(item.name)) {
        prepared = await normalizeTFMImage(item);
      } else if (/\.(pdf|docx|pptx|xlsx?)$/i.test(item.name)) {
        if (item.size > 8 * 1024 * 1024) throw Error("Choose a document smaller than 8 MB.");
        const data = new FormData();
        data.append("file", item);
        const result = await api("/api/documents/extract", {method: "POST", body: data});
        prepared = {name: item.name, text: result.text};
      } else {
        if (!/\.(txt|md|csv|json|py|js|ts|html|xml|css|sql|yaml|yml|tsx|jsx)$/i.test(item.name)) throw Error("Unsupported file type. Choose a document, image or text file.");
        if (item.size > 48000) throw Error("Choose a text file under 48 KB.");
        const fileText = await item.text();
        if (fileText.includes("\u0000")) throw Error("Choose a UTF-8 text document.");
        prepared = {name: item.name, text: fileText};
      }
      if (version !== fileVersion) return;
      files.push(prepared);
    }
    files.sort((a, b) => Number(b.kind === "image") - Number(a.kind === "image"));
    attachment = files.length === 1 ? files[0] : {...files[0], files};
    attachmentReading = false;
    renderTFMAttachment();
  } catch (error) {
    if (version !== fileVersion) return;
    clearAttachment();
    status(error.message, true);
  }
}

$("file").onchange = () => processSelectedFile($("file").files[0], [...$("file").files].slice(1));

$("remove-file").onclick = clearAttachment;

// Unified Plus menu, header menus, temp chat, drag-drop, and clipboard paste
function positionPlusMenu() {
  const menu = $("plus-menu");
  if (!menu || menu.hidden) return;
  const rect = $("composer").getBoundingClientRect();
  const view = window.visualViewport;
  const edge = (view?.offsetTop || 0) + 10;
  const bottom = edge + (view?.height || window.innerHeight) - 20;
  const above = rect.top - edge - 8;
  const below = bottom - rect.bottom - 8;
  const opensUp = above >= below;
  const available = Math.max(80, opensUp ? above : below);
  menu.style.width = rect.width + "px";
  menu.style.left = rect.left + "px";
  menu.style.maxHeight = Math.min(320, available) + "px";
  const top = opensUp ? rect.top - menu.offsetHeight - 8 : rect.bottom + 8;
  menu.style.top = Math.max(edge, Math.min(top, bottom - menu.offsetHeight)) + "px";
}

if (window.ResizeObserver) new ResizeObserver(positionPlusMenu).observe($("composer"));
window.visualViewport?.addEventListener("resize", positionPlusMenu);
window.visualViewport?.addEventListener("scroll", positionPlusMenu);


function _onPlusMenuViewportChange() {
  positionPlusMenu();
}

async function renderPlusDynamicTools() {
  const host = $("plus-dynamic-tools");
  const sep = $("plus-dynamic-sep");
  if (!host || !sep) return;
  try {
    if (!cachedConnectors.length) {
      const [cData, pData, sData] = await Promise.all([
        fetch("/api/connectors").then(r => r.json()).catch(() => ({ connectors: [] })),
        fetch("/api/plugins").then(r => r.json()).catch(() => ({ plugins: [], mcp_servers: [] })),
        fetch("/api/skills").then(r => r.json()).catch(() => ({ skills: [] }))
      ]);
      cachedConnectors = cData.connectors || [];
      cachedUserPlugins = pData.plugins || [];
      cachedMcpServers = pData.mcp_servers || [];
      cachedUserSkills = sData.skills || [];
    }
  } catch {}

  host.replaceChildren();
  const items = [];
  for (const c of cachedConnectors) {
    if (!c.connected) continue;
    items.push({
      icon: _pluginIconHtml(c.provider),
      label: c.name || c.provider,
      desc: c.account?.login ? `Connected as ${c.account.login}` : "Attach authorized resource",
      onClick: () => openResourcePicker(c.provider)
    });
  }
  for (const p of cachedUserPlugins) {
    if (!p.enabled) continue;
    items.push({
      icon: PLUGIN_FALLBACK_ICON,
      label: p.name,
      desc: p.description || "Enabled custom plugin",
      onClick: () => {
        if (!input.value.trim()) input.value = `Use ${p.name} to `;
        resizeInput();
        updateControls();
        input.focus({ preventScroll: true });
      }
    });
  }
  for (const m of cachedMcpServers) {
    if (!m.enabled || m.status !== "connected") continue;
    items.push({
      icon: PLUGIN_FALLBACK_ICON,
      label: m.name,
      desc: `MCP · ${(m.tools || []).length} tools`,
      onClick: () => {
        if (!input.value.trim()) input.value = `Use MCP server ${m.name} to `;
        resizeInput();
        updateControls();
        input.focus({ preventScroll: true });
      }
    });
  }
  for (const sk of cachedUserSkills) {
    if (!sk.enabled) continue;
    items.push({
      icon: '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3z"/></svg>',
      label: sk.name,
      desc: sk.description || "Enabled skill",
      onClick: () => {
        const trigger = (sk.triggers && sk.triggers[0]) || sk.name;
        if (!input.value.trim()) input.value = `${trigger}: `;
        resizeInput();
        updateControls();
        input.focus({ preventScroll: true });
      }
    });
  }

  for (const it of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "menuitem";
    btn.className = "plus-menu-item";
    btn.innerHTML = `${it.icon}<span class="plus-item-label"></span><span class="plus-item-desc"></span>`;
    btn.querySelector(".plus-item-label").textContent = it.label;
    btn.querySelector(".plus-item-desc").textContent = it.desc;
    btn.addEventListener("click", () => {
      setPlusMenuOpen(false);
      it.onClick();
    });
    host.append(btn);
  }
  const hasDynamic = items.length > 0;
  host.hidden = !hasDynamic;
  sep.hidden = !hasDynamic;
  positionPlusMenu();
}

function setPlusMenuOpen(open, restoreFocus = false) {
  const menu = $("plus-menu");
  const btn = $("attach");
  if (!menu || !btn) return;
  if (open) {
    showPicker(null);
    if (menu.parentElement !== document.body) {
      document.body.appendChild(menu);
    }
    menu.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    menu.scrollTop = 0;
    renderPlusDynamicTools();
    positionPlusMenu();
    window.addEventListener("resize", _onPlusMenuViewportChange);
    window.addEventListener("scroll", _onPlusMenuViewportChange, true);
    const first = menu.querySelector('button[role="menuitem"]');
    first?.focus({ preventScroll: true });
  } else {
    menu.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    window.removeEventListener("resize", _onPlusMenuViewportChange);
    window.removeEventListener("scroll", _onPlusMenuViewportChange, true);
    if (restoreFocus) btn.focus({ preventScroll: true });
  }
}

function _visibleHeaderMenuButtons() {
  const menu = $("header-more-menu");
  if (!menu) return [];
  return Array.from(menu.querySelectorAll('button[role="menuitem"]')).filter(
    el => !el.hidden && getComputedStyle(el).display !== "none"
  );
}

function syncHeaderOverflowVisibility() {
  const btn = $("more-header-btn");
  const menu = $("header-more-menu");
  if (!btn || !menu) return;
  const sep = menu.querySelector(".plus-menu-sep");
  if (sep) {
    const mobileItems = ["#menu-temp-chat-mobile", "#menu-open-workspace", "#menu-open-telemetry"]
      .map(s => menu.querySelector(s))
      .filter(el => el && !el.hidden && getComputedStyle(el).display !== "none");
    sep.hidden = mobileItems.length === 0 || !state.selected;
  }
  const hasItems = _visibleHeaderMenuButtons().length > 0;
  btn.hidden = !hasItems;
  if (!hasItems) setHeaderMoreOpen(false);
}

function setHeaderMoreOpen(open, restoreFocus = false) {
  const menu = $("header-more-menu");
  const btn = $("more-header-btn");
  if (!menu || !btn) return;
  if (open && _visibleHeaderMenuButtons().length === 0) {
    menu.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    return;
  }
  menu.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
  if (!open && restoreFocus && !btn.hidden) btn.focus();
}

$("attach").onclick = event => {
  event.stopPropagation();
  const menu = $("plus-menu");
  if (!menu) { $("file").click(); return; }
  const next = menu.hidden;
  setHeaderMoreOpen(false);
  setPlusMenuOpen(next);
};

$("more-header-btn")?.addEventListener("click", event => {
  event.stopPropagation();
  const menu = $("header-more-menu");
  if (!menu) return;
  const next = menu.hidden;
  setPlusMenuOpen(false);
  setHeaderMoreOpen(next);
});

document.addEventListener("click", event => {
  if (!$("plus-menu")?.hidden && !$("plus-menu")?.contains(event.target) && !$("attach")?.contains(event.target)) {
    setPlusMenuOpen(false);
  }
  if (!$("header-more-menu")?.hidden && !$("header-more-menu")?.contains(event.target) && !$("more-header-btn")?.contains(event.target)) {
    setHeaderMoreOpen(false);
  }
});

document.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    const wasPlusOpen = !$("plus-menu")?.hidden;
    const wasHeaderOpen = !$("header-more-menu")?.hidden;
    setPlusMenuOpen(false, wasPlusOpen);
    setHeaderMoreOpen(false, wasHeaderOpen);
  }
});

$("plus-menu")?.addEventListener("keydown", e => {
  const items = [...$("plus-menu").querySelectorAll('button[role="menuitem"]')].filter(el => !el.hidden && el.offsetParent !== null);
  if (!items.length) return;
  const idx = items.indexOf(document.activeElement);
  if (e.key === "ArrowDown") {
    e.preventDefault();
    items[(idx + 1) % items.length].focus();
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    items[(idx - 1 + items.length) % items.length].focus();
  } else if (e.key === "Home") {
    e.preventDefault();
    items[0].focus();
  } else if (e.key === "End") {
    e.preventDefault();
    items[items.length - 1].focus();
  }
});

$("plus-upload-files")?.addEventListener("click", () => {
  setPlusMenuOpen(false);
  $("file").click();
});

$("plus-project-files")?.addEventListener("click", () => {
  setPlusMenuOpen(false);
  $("library-dialog")?.showModal?.();
  loadLibraryItems?.();
});

$("plus-generate-image")?.addEventListener("click", () => {
  setPlusMenuOpen(false);
  if (!input.value.trim()) input.value = "Generate an image of ";
  resizeInput();
  updateControls();
  input.focus({ preventScroll: true });
});

$("plus-web-search")?.addEventListener("click", () => {
  setPlusMenuOpen(false);
  if (!input.value.trim()) input.value = "Search the web for ";
  resizeInput();
  updateControls();
  input.focus({ preventScroll: true });
});

$("plus-deep-research")?.addEventListener("click", () => {
  setPlusMenuOpen(false);
  if (!input.value.trim()) input.value = "Conduct deep research with sources on: ";
  resizeInput();
  updateControls();
  input.focus({ preventScroll: true });
});

// Sketch Canvas Tool
(() => {
  const dlg = $("sketch-dialog");
  const canvas = $("sketch-canvas");
  if (!dlg || !canvas) return;
  const ctx = canvas.getContext("2d");
  const undoStack = [];
  let drawing = false;

  const resetCanvas = () => {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    undoStack.length = 0;
  };
  resetCanvas();

  const getPos = e => {
    const r = canvas.getBoundingClientRect();
    const cx = e.touches ? e.touches[0].clientX : e.clientX;
    const cy = e.touches ? e.touches[0].clientY : e.clientY;
    return { x: ((cx - r.left) / r.width) * canvas.width, y: ((cy - r.top) / r.height) * canvas.height };
  };

  const startDraw = e => {
    e.preventDefault();
    undoStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (undoStack.length > 20) undoStack.shift();
    drawing = true;
    const p = getPos(e);
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.strokeStyle = $("sketch-color")?.value || "#111111";
    ctx.lineWidth = Number($("sketch-size")?.value || 4);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
  };

  const moveDraw = e => {
    if (!drawing) return;
    e.preventDefault();
    const p = getPos(e);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
  };

  const endDraw = () => { drawing = false; };

  canvas.addEventListener("pointerdown", startDraw);
  canvas.addEventListener("pointermove", moveDraw);
  window.addEventListener("pointerup", endDraw);

  $("sketch-undo")?.addEventListener("click", () => {
    const prev = undoStack.pop();
    if (prev) ctx.putImageData(prev, 0, 0);
  });
  $("sketch-clear")?.addEventListener("click", resetCanvas);
  $("sketch-attach")?.addEventListener("click", () => {
    canvas.toBlob(blob => {
      if (!blob) return;
      const file = new File([blob], `sketch-${Date.now()}.png`, { type: "image/png" });
      processSelectedFile(file);
      dlg.close();
      input.focus({ preventScroll: true });
    }, "image/png");
  });

  $("plus-sketch")?.addEventListener("click", () => {
    setPlusMenuOpen(false);
    resetCanvas();
    if (!dlg.open) dlg.showModal();
  });
})();

function resetTemporaryChat() {
  state.temporaryTurns = [];
  state.temporaryChat = false;
  $("temp-chat-btn")?.setAttribute("aria-pressed", "false");
  if ($("temp-chat-badge")) $("temp-chat-badge").hidden = true;
}

$("temp-chat-btn")?.addEventListener("click", () => {
  if (state.busy) return;
  if (!state.temporarySupported) { status("Temporary chat requires the updated local server.", true); return; }
  const enable = !state.temporaryChat;
  newChat(true);
  state.temporaryChat = enable;
  $("temp-chat-btn").setAttribute("aria-pressed", String(state.temporaryChat));
  const badge = $("temp-chat-badge");
  if (badge) badge.hidden = !state.temporaryChat;
  status(state.temporaryChat ? "Temporary chat enabled — won't update memory." : "");
});

$("share-chat-btn")?.addEventListener("click", async () => {
  if (!state.selected) return;
  try {
    const chat = await api("/api/chats/" + state.selected);
    const md = (chat.messages || []).map(m => `### ${m.role === "user" ? "User" : "ThinkFrame AI"}\n${m.content}`).join("\n\n");
    await navigator.clipboard.writeText(`# ${chat.title || "ThinkFrame AI Conversation"}\n\n${md}`);
    status("Conversation copied to clipboard for sharing.");
  } catch {
    $("export-all-btn")?.click();
  }
});

$("menu-rename-chat")?.addEventListener("click", async () => {
  setHeaderMoreOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  const next = window.prompt("Rename conversation", activeChat.title || "New chat");
  if (next && next.trim()) {
    await api("/api/chats/" + activeChat.id, json("PATCH", { title: next.trim() }));
    await refresh();
  }
});

$("menu-pin-chat")?.addEventListener("click", async () => {
  setHeaderMoreOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  await api("/api/chats/" + activeChat.id, json("PATCH", { pinned: !activeChat.pinned }));
  await refresh();
});

$("menu-move-project")?.addEventListener("click", async () => {
  setHeaderMoreOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  const projects = await api("/api/projects").catch(() => []);
  if (!projects.length) {
    status("Create a project in Workspace first.");
    return;
  }
  const listStr = projects.map((p, i) => `${i + 1}. ${p.name}`).join("\n");
  const pick = window.prompt(`Move to project (enter number, or 0 for none):\n${listStr}`);
  if (pick === null) return;
  const idx = parseInt(pick, 10);
  const pid = idx > 0 && projects[idx - 1] ? projects[idx - 1].id : "";
  await api("/api/chats/" + activeChat.id, json("PATCH", { project_id: pid }));
  await refresh();
  status(pid ? "Moved to project." : "Removed from project.");
});

$("menu-branch-chat")?.addEventListener("click", async () => {
  setHeaderMoreOpen(false);
  if (!state.selected) return;
  const branched = await api(`/api/chats/${state.selected}/branch`, json("POST", {}));
  await refresh();
  state.selected = branched.id;
  showChat(branched);
  renderHistory();
  status("Conversation branched.");
});

$("menu-archive-chat")?.addEventListener("click", async () => {
  setHeaderMoreOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (!activeChat) return;
  await api("/api/chats/" + activeChat.id, json("PATCH", { archived: true }));
  newChat();
  await refresh();
  status("Conversation archived.");
});

$("menu-delete-chat")?.addEventListener("click", () => {
  setHeaderMoreOpen(false);
  const activeChat = state.chats.find(c => c.id === state.selected);
  if (activeChat) openDeleteChatDialog(activeChat, $("more-header-btn"));
});

$("menu-temp-chat-mobile")?.addEventListener("click", () => {
  setHeaderMoreOpen(false);
  $("temp-chat-btn")?.click();
});

$("menu-export-chat")?.addEventListener("click", () => {
  setHeaderMoreOpen(false);
  $("export-all-btn")?.click();
});

const composerEl = $("composer");
if (composerEl) {
  composerEl.addEventListener("dragover", e => { e.preventDefault(); composerEl.classList.add("is-dragover"); });
  composerEl.addEventListener("dragleave", () => composerEl.classList.remove("is-dragover"));
  composerEl.addEventListener("drop", e => {
    e.preventDefault();
    composerEl.classList.remove("is-dragover");
    const f = e.dataTransfer?.files?.[0];
    if (f) processSelectedFile(f, [...e.dataTransfer.files].slice(1));
  });
}

input.addEventListener("paste", e => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type?.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) { e.preventDefault(); processSelectedFile(f); break; }
    }
  }
});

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
// Hydrate cached sidebar immediately (<5ms) and fetch fresh history in parallel with connection/model checks
if (!hydrateChatsFromCache()) {
  state.chatsLoading = true;
  renderHistory();
}
refresh().catch(() => {});
checkConnection();

// V3 Workspace & Telemetry Modal Wiring
const wsDlg = $("workspace-dialog");
async function openWorkspaceModal() {
  if (!wsDlg) return;
  wsDlg.showModal();
  try {
    const [files, tasks, images, gh] = await Promise.all([
      fetch("/api/workspace/files").then(r => r.json()).catch(() => []),
      fetch("/api/tasks").then(r => r.json()).catch(() => []),
      fetch("/api/images").then(r => r.json()).catch(() => []),
      fetch("/api/github/status").then(r => r.json()).catch(() => ({})),
    ]);
    const ghAuth = gh?.auth || {};
    const ghStatus = $("ws-gh-status");
    const ghConnBtn = $("ws-gh-connect");
    const ghDiscBtn = $("ws-gh-disconnect");
    if (ghStatus) {
      const branch = gh?.local_git?.branch || "main";
      ghStatus.textContent = ghAuth.authenticated
        ? `GitHub: Connected (@${ghAuth.login}) · Local branch: ${branch}`
        : `GitHub: Not connected · Local branch: ${branch}`;
    }
    if (ghConnBtn) {
      ghConnBtn.hidden = Boolean(ghAuth.authenticated);
      ghConnBtn.onclick = async () => {
        const cid = prompt("Enter your GitHub OAuth App Client ID (Device Flow enabled):");
        if (!cid) return;
        const res = await fetch("/api/github/oauth/start?client_id=" + encodeURIComponent(cid), { method: "POST" }).then(r => r.json());
        if (res.user_code && res.verification_uri) {
          alert(`Open ${res.verification_uri} and enter code: ${res.user_code}`);
        } else {
          alert(res.message || "OAuth start failed.");
        }
      };
    }
    if (ghDiscBtn) {
      ghDiscBtn.hidden = !ghAuth.authenticated;
      ghDiscBtn.onclick = async () => {
        await fetch("/api/github/disconnect", { method: "POST" });
        openWorkspaceModal();
      };
    }
    const diffBtn = $("ws-view-diff");
    if (diffBtn) {
      diffBtn.onclick = async () => {
        const res = await fetch("/api/workspace/tools", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "inspect_git_diff", args: {} }),
        }).then(r => r.json());
        $("ws-file-preview").textContent = res.diff || "No unstaged changes.";
      };
    }
    const listEl = $("ws-file-list");
    listEl.innerHTML = "";
    (files || []).slice(0, 100).forEach(f => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = f;
      b.style.cssText = "display:block;width:100%;text-align:left;padding:4px 6px;font-size:12px;border-radius:4px;";
      b.onclick = async () => {
        const res = await fetch("/api/workspace/file?path=" + encodeURIComponent(f)).then(r => r.json());
        $("ws-file-preview").textContent = res.content || res.error || "";
      };
      listEl.appendChild(b);
    });
    const taskEl = $("ws-tasks-list");
    taskEl.innerHTML = "<strong>Autonomous Tasks:</strong> " + (tasks.length ? "" : "None");
    tasks.slice(0, 8).forEach(t => {
      const div = document.createElement("div");
      div.textContent = `[${t.status}] ${t.title} (${t.current_phase})`;
      taskEl.appendChild(div);
    });
    const galEl = $("ws-gallery");
    galEl.innerHTML = "";
    images.slice(0, 8).forEach(img => {
      const el = document.createElement("img");
      el.src = img.url;
      el.alt = img.prompt || "Generated image";
      el.title = img.prompt || "";
      el.style.cssText = "width:96px;height:96px;object-fit:cover;border-radius:6px;border:1px solid var(--border);";
      const preview = makeActionBtn("","Preview image",()=>openImageViewer(el.src,el.alt));
      preview.append(el);
      galEl.appendChild(preview);
    });
  } catch {
    $("ws-file-list").textContent = "Failed to load workspace.";
  }
}

const telDlg = $("telemetry-dialog");
async function openTelemetryModal() {
  if (!telDlg) return;
  telDlg.showModal();
  try {
    const data = await fetch("/api/telemetry").then(r => r.json());
    const hw = data.hardware || {};
    const inf = data.inference || {};
    $("telemetry-body").innerHTML = `
      <div class="popover-row"><span>Engine</span><strong>${inf.engine || "llama.cpp (CUDA)"} (${inf.status || "stopped"})</strong></div>
      <div class="popover-row"><span>Active Model</span><strong>${inf.active_model || "Not loaded"}</strong></div>
      <div class="popover-row"><span>GPU</span><strong>${hw.gpu_name || "N/A"} (${hw.gpu_vram_free_mb || 0} / ${hw.gpu_vram_total_mb || 0} MB free)</strong></div>
      <div class="popover-row"><span>GPU Layers / Context</span><strong>${inf.gpu_layers_loaded || 0} layers · ${inf.context_length || 4096} ctx</strong></div>
      <div class="popover-row"><span>Speed</span><strong>${inf.last_gen_tps || 0} tok/s (TTFT: ${inf.last_ttft_ms || 0} ms)</strong></div>
      <div class="popover-row"><span>CPU / RAM</span><strong>${hw.cpu_model || ""} (${hw.cpu_utilization_pct || 0}%)</strong></div>
      <div class="popover-row"><span>Internet</span><strong>${data.online ? "Online" : "Offline"}</strong></div>
    `;
  } catch {
    $("telemetry-body").textContent = "Failed to load telemetry.";
  }
}

const CONNECTOR_LABELS = {
  github: "GitHub",
  google_drive: "Google Drive",
  figma: "Figma",
  vercel: "Vercel",
  gitlab: "GitLab",
  notion: "Notion",
};

const CONNECTOR_ABBR = {
  github: "GH",
  google_drive: "GD",
  figma: "FG",
  vercel: "VC",
  gitlab: "GL",
  notion: "NT",
};

function renderResourceChips() {
  const bar = $("resource-chips");
  if (!bar) return;
  bar.replaceChildren();
  bar.hidden = state.attachedResources.length === 0;
  state.attachedResources.forEach((res, idx) => {
    const chip = document.createElement("span");
    chip.className = "resource-chip";
    const label = document.createElement("span");
    label.textContent = `${CONNECTOR_LABELS[res.provider] || res.provider} · ${res.title}`;
    const rem = document.createElement("button");
    rem.type = "button";
    rem.setAttribute("aria-label", `Remove ${res.title}`);
    rem.textContent = "×";
    rem.onclick = () => {
      state.attachedResources.splice(idx, 1);
      renderResourceChips();
    };
    chip.append(label, rem);
    bar.append(chip);
  });
}

function addAttachedResource(res) {
  if (!res || !res.provider || !res.id) return;
  if (!state.attachedResources.some(x => x.provider === res.provider && x.id === res.id)) {
    state.attachedResources.push(res);
    renderResourceChips();
  }
}

async function openResourcePicker(provider) {
  const dlg = $("connector-resource-dialog");
  const title = $("crd-title");
  const list = $("crd-list");
  const search = $("crd-search");
  if (!dlg || !list) return;
  if (title) title.textContent = `Attach from ${CONNECTOR_LABELS[provider] || provider}`;
  list.textContent = "Loading resources…";
  dlg.showModal();

  const load = async (q = "") => {
    try {
      const data = await fetch(`/api/connectors/${encodeURIComponent(provider)}/resources?q=${encodeURIComponent(q)}`).then(r => r.json());
      if (!data.connected) {
        list.innerHTML = "";
        const msg = document.createElement("p");
        msg.textContent = `${CONNECTOR_LABELS[provider] || provider} is not connected yet.`;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "action-btn";
        btn.textContent = "Open Plugins";
        btn.onclick = () => {
          dlg.close();
          openSettingsDialog("integrations");
        };
        list.append(msg, btn);
        return;
      }
      const items = data.resources || [];
      if (!items.length) {
        list.textContent = "No matching resources found.";
        return;
      }
      list.replaceChildren();
      items.forEach(item => {
        const row = document.createElement("div");
        row.className = "memory-item";
        const span = document.createElement("span");
        span.textContent = item.title;
        const pick = document.createElement("button");
        pick.type = "button";
        pick.className = "action-btn";
        pick.textContent = "Attach";
        pick.onclick = () => {
          addAttachedResource(item);
          dlg.close();
          input.focus({ preventScroll: true });
        };
        row.append(span, pick);
        list.append(row);
      });
    } catch {
      list.textContent = "Failed to load resources.";
    }
  };

  if (search) {
    search.value = "";
    search.oninput = () => load(search.value.trim());
  }
  load("");
}

let cachedConnectors = [];

let settingsManagedProvider = null;

function renderSettingsPluginDetail(c) {
  const list = $("integrations-list");
  if (!list || !c) return;
  settingsManagedProvider = c.provider;
  list.replaceChildren();

  const backBtn = document.createElement("button");
  backBtn.type = "button";
  backBtn.className = "plugins-back-btn";
  backBtn.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 3.5L5.5 8 10 12.5"/></svg><span>Back to Plugins</span>';
  backBtn.addEventListener("click", () => {
    settingsManagedProvider = null;
    renderIntegrationsList();
  });

  const detail = document.createElement("div");
  detail.className = "settings-plugin-detail";

  const head = document.createElement("div");
  head.className = "settings-plugin-row";
  const info = document.createElement("div");
  info.className = "settings-plugin-info";
  const logo = document.createElement("div");
  logo.className = "settings-plugin-logo";
  logo.innerHTML = _pluginIconHtml(c.provider);
  const meta = document.createElement("div");
  meta.className = "settings-plugin-meta";
  const name = document.createElement("div");
  name.className = "settings-plugin-name";
  name.textContent = c.name || c.provider;
  const sub = document.createElement("div");
  sub.className = "settings-plugin-sub";
  sub.textContent = c.account?.login ? `Connected as ${c.account.login}` : "Connected";
  meta.append(name, sub);
  info.append(logo, meta);

  const actions = document.createElement("div");
  actions.className = "settings-plugin-actions";
  const reconnBtn = document.createElement("button");
  reconnBtn.type = "button";
  reconnBtn.className = "action-btn";
  reconnBtn.textContent = "Reauthorize";
  reconnBtn.addEventListener("click", () => startConnectorAuth(c.provider));

  const discBtn = document.createElement("button");
  discBtn.type = "button";
  discBtn.className = "action-btn";
  discBtn.textContent = "Disconnect";
  discBtn.addEventListener("click", async () => {
    const label = c.name || c.provider;
    if (!(await showConfirmDialog({ title: `Disconnect ${label}?`, message: `Disconnect ${label}? External tools for this plugin will stop working until reconnected.`, confirmLabel: "Disconnect", danger: true }))) return;
    await fetch(`/api/connectors/${encodeURIComponent(c.provider)}/disconnect`, { method: "POST" });
    settingsManagedProvider = null;
    await loadIntegrationsUI();
    status(`${label} disconnected.`);
  });
  actions.append(reconnBtn, discBtn);
  head.append(info, actions);

  const permsBox = document.createElement("div");
  permsBox.className = "settings-plugin-perms";
  const permsTitle = document.createElement("div");
  permsTitle.className = "settings-plugin-name";
  permsTitle.textContent = "Granted permissions";
  permsBox.append(permsTitle);
  const currentPerms = new Set(c.permissions?.length ? c.permissions : ["read", "search"]);
  for (const [permKey, permLabel] of [
    ["read", "Read authorized files and metadata"],
    ["search", "Search across connected resources"],
    ["write", "Create or update items when requested"]
  ]) {
    const row = document.createElement("label");
    row.className = "checkbox-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = currentPerms.has(permKey);
    cb.addEventListener("change", async () => {
      if (cb.checked) currentPerms.add(permKey);
      else currentPerms.delete(permKey);
      await fetch(`/api/connectors/${encodeURIComponent(c.provider)}/permissions`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ permissions: [...currentPerms] })
      }).catch(() => {});
      await loadIntegrationsUI();
    });
    const span = document.createElement("span");
    span.textContent = permLabel;
    row.append(cb, span);
    permsBox.append(row);
  }

  detail.append(head, permsBox);
  list.append(backBtn, detail);
}

function renderIntegrationsList() {
  const list = $("integrations-list");
  if (!list) return;
  const connected = cachedConnectors.filter(c => c.connected);

  if (settingsManagedProvider) {
    const active = connected.find(c => c.provider === settingsManagedProvider);
    if (active) {
      renderSettingsPluginDetail(active);
      return;
    }
    settingsManagedProvider = null;
  }

  list.replaceChildren();
  if (!connected.length && !cachedUserPlugins.length && !cachedMcpServers.length) {
    const empty = document.createElement("div");
    empty.className = "settings-plugin-empty";
    const h3 = document.createElement("h3");
    h3.textContent = "No connected plugins";
    const p = document.createElement("p");
    p.textContent = "Connect plugins to use external tools in ThinkFrame AI.";
    const exploreBtn = document.createElement("button");
    exploreBtn.type = "button";
    exploreBtn.className = "action-btn retry-emphasis";
    exploreBtn.textContent = "Explore plugins";
    exploreBtn.addEventListener("click", () => {
      closeSettingsPage({ skipPush: true });
      openPluginsPage();
    });
    empty.append(h3, p, exploreBtn);
    list.append(empty);
    return;
  }

  connected.forEach(c => {
    const row = document.createElement("div");
    row.className = "settings-plugin-row";
    row.dataset.provider = c.provider;

    const info = document.createElement("div");
    info.className = "settings-plugin-info";
    const logo = document.createElement("div");
    logo.className = "settings-plugin-logo";
    logo.innerHTML = _pluginIconHtml(c.provider);
    const meta = document.createElement("div");
    meta.className = "settings-plugin-meta";
    const name = document.createElement("div");
    name.className = "settings-plugin-name";
    name.textContent = c.name || c.provider;
    const sub = document.createElement("div");
    sub.className = "settings-plugin-sub";
    sub.textContent = c.account?.login ? `Connected as ${c.account.login}` : "Connected";
    meta.append(name, sub);
    info.append(logo, meta);

    const actions = document.createElement("div");
    actions.className = "settings-plugin-actions";
    const manageBtn = document.createElement("button");
    manageBtn.type = "button";
    manageBtn.className = "action-btn";
    manageBtn.textContent = "Manage";
    manageBtn.addEventListener("click", () => renderSettingsPluginDetail(c));
    actions.append(manageBtn);

    row.append(info, actions);
    list.append(row);
  });

  for (const p of cachedUserPlugins) {
    const row = document.createElement("div");
    row.className = "settings-plugin-row";
    const info = document.createElement("div");
    info.className = "settings-plugin-info";
    const logo = document.createElement("div");
    logo.className = "settings-plugin-logo";
    logo.innerHTML = PLUGIN_FALLBACK_ICON;
    const meta = document.createElement("div");
    meta.className = "settings-plugin-meta";
    const name = document.createElement("div");
    name.className = "settings-plugin-name";
    name.textContent = p.name;
    const sub = document.createElement("div");
    sub.className = "settings-plugin-sub";
    sub.textContent = `${p.enabled ? "Enabled" : "Disabled"} · v${p.version} · ${p.source_type}`;
    meta.append(name, sub);
    info.append(logo, meta);

    const actions = document.createElement("div");
    actions.className = "settings-plugin-actions";
    const tog = document.createElement("button");
    tog.type = "button";
    tog.className = "action-btn";
    tog.textContent = p.enabled ? "Disable" : "Enable";
    tog.addEventListener("click", async () => {
      await fetch(`/api/plugins/${encodeURIComponent(p.id)}/toggle`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !p.enabled })
      });
      await loadIntegrationsUI();
    });
    const del = document.createElement("button");
    del.type = "button";
    del.className = "action-btn";
    del.textContent = "Uninstall";
    del.addEventListener("click", async () => {
      if (!(await showConfirmDialog({ title: "Uninstall plugin?", message: `Uninstall plugin "${p.name}"?`, confirmLabel: "Uninstall", danger: true }))) return;
      await fetch(`/api/plugins/${encodeURIComponent(p.id)}`, { method: "DELETE" });
      await loadIntegrationsUI();
      status(`Uninstalled "${p.name}".`);
    });
    actions.append(tog, del);
    row.append(info, actions);
    list.append(row);
  }

  for (const m of cachedMcpServers) {
    const row = document.createElement("div");
    row.className = "settings-plugin-row";
    const info = document.createElement("div");
    info.className = "settings-plugin-info";
    const logo = document.createElement("div");
    logo.className = "settings-plugin-logo";
    logo.innerHTML = PLUGIN_FALLBACK_ICON;
    const meta = document.createElement("div");
    meta.className = "settings-plugin-meta";
    const name = document.createElement("div");
    name.className = "settings-plugin-name";
    name.textContent = m.name;
    const sub = document.createElement("div");
    sub.className = "settings-plugin-sub";
    sub.textContent = `MCP (${String(m.transport || "MCP").toUpperCase()}) · ${m.status} · ${(m.tools || []).length} tools`;
    meta.append(name, sub);
    info.append(logo, meta);

    const actions = document.createElement("div");
    actions.className = "settings-plugin-actions";
    const reconn = document.createElement("button");
    reconn.type = "button";
    reconn.className = "action-btn";
    reconn.textContent = "Reconnect";
    reconn.addEventListener("click", async () => {
      await fetch(`/api/mcp/servers/${encodeURIComponent(m.id)}/connect`, { method: "POST" });
      await loadIntegrationsUI();
    });
    const del = document.createElement("button");
    del.type = "button";
    del.className = "action-btn";
    del.textContent = "Remove";
    del.addEventListener("click", async () => {
      if (!(await showConfirmDialog({ title: "Remove MCP server?", message: `Remove MCP server "${m.name}"?`, confirmLabel: "Remove", danger: true }))) return;
      await fetch(`/api/mcp/servers/${encodeURIComponent(m.id)}`, { method: "DELETE" });
      await loadIntegrationsUI();
      status(`Removed MCP server "${m.name}".`);
    });
    actions.append(reconn, del);
    row.append(info, actions);
    list.append(row);
  }

  const footer = document.createElement("div");
  footer.style.paddingTop = "16px";
  const exploreBtn = document.createElement("button");
  exploreBtn.type = "button";
  exploreBtn.className = "action-btn";
  exploreBtn.textContent = "Explore plugins";
  exploreBtn.addEventListener("click", () => {
    closeSettingsPage({ skipPush: true });
    openPluginsPage();
  });
  footer.append(exploreBtn);
  list.append(footer);
}

async function startConnectorAuth(provider) {
  const msgEl = $("integrations-status-msg");
  try {
    const res = await fetch(`/api/connectors/${encodeURIComponent(provider)}/connect`, { method: "POST" }).then(r => r.json());
    if (res.authorize_url) {
      window.open(res.authorize_url, "_blank", "width=600,height=720");
      if (msgEl) {
        msgEl.hidden = false;
        msgEl.textContent = `Complete authorization in the opened ${CONNECTOR_LABELS[provider] || provider} window.`;
      }
    } else if (res.user_code && res.verification_uri) {
      if (msgEl) {
        msgEl.hidden = false;
        msgEl.textContent = `Open ${res.verification_uri} and enter code: ${res.user_code}`;
      }
      window.open(res.verification_uri, "_blank");
    } else if (msgEl) {
      msgEl.hidden = false;
      msgEl.textContent = res.message || res.error || "Authorization requires OAuth app configuration.";
    }
  } catch {
    if (msgEl) {
      msgEl.hidden = false;
      msgEl.textContent = "Failed to initiate authorization.";
    }
  }
}

async function loadIntegrationsUI() {
  const list = $("integrations-list");
  if (!list) return;
  try {
    const [data, plugData] = await Promise.all([
      fetch("/api/connectors").then(r => r.json()),
      fetch("/api/plugins").then(r => r.json()).catch(() => ({ plugins: [], mcp_servers: [] }))
    ]);
    cachedConnectors = data.connectors || [];
    cachedUserPlugins = plugData.plugins || [];
    cachedMcpServers = plugData.mcp_servers || [];
    renderIntegrationsList();
  } catch {
    list.textContent = "Failed to load plugins.";
  }
}

window.addEventListener("message", ev => {
  if (ev?.data?.type === "connector-oauth-done") {
    loadIntegrationsUI();
    const page = $("plugins-page");
    if (page && !page.hidden) {
      openPluginsPage({ skipPush: true, view: pluginsPageView, provider: pluginsSelectedProvider });
    }
  }
});

const PLUGIN_SVG_ICONS = {
  github: '<svg viewBox="0 0 24 24" width="22" height="22" fill="currentColor" aria-hidden="true"><path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z"/></svg>',
  google_drive: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 3h6l6 10.5-3 5.5H6l-3-5.5L9 3z"/><path d="M3 13.5h18"/><path d="M15 3l-6 16"/></svg>',
  figma: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 3h3v6H9a3 3 0 0 1 0-6z"/><path d="M12 3h3a3 3 0 0 1 0 6h-3V3z"/><path d="M9 9h3v6H9a3 3 0 0 1 0-6z"/><circle cx="15" cy="12" r="3"/><path d="M9 15h3v3a3 3 0 1 1-3-3z"/></svg>',
  vercel: '<svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor" aria-hidden="true"><path d="M12 4L21 20H3L12 4Z"/></svg>',
  gitlab: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 13.5L12 21 2 13.5 5 4l3 7h8l3-7 3 9.5z"/></svg>',
  notion: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 16V8l8 8V8"/></svg>'
};
const PLUGIN_FALLBACK_ICON = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22v-5"/><path d="M9 8V2"/><path d="M15 8V2"/><path d="M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z"/></svg>';

const PLUGIN_CATEGORY_MAP = {
  github: { category: "Developer tools", popular: true },
  vercel: { category: "Developer tools", popular: false },
  gitlab: { category: "Developer tools", popular: false },
  google_drive: { category: "Productivity", popular: true },
  notion: { category: "Productivity", popular: true },
  figma: { category: "Design", popular: true }
};

let pluginsPageFilter = "all";
let pluginsPageView = "directory";
let pluginsSelectedProvider = null;

function _pluginIconHtml(provider) {
  return PLUGIN_SVG_ICONS[provider] || PLUGIN_FALLBACK_ICON;
}

function _setPluginsStatus(msg = "") {
  const el = $("plugins-status");
  if (!el) return;
  if (!msg) {
    el.hidden = true;
    el.textContent = "";
  } else {
    el.hidden = false;
    el.textContent = msg;
  }
}

function _setPluginsAddMenuOpen(open) {
  const menu = $("plugins-add-menu");
  const btn = $("plugins-add-btn");
  if (!menu || !btn) return;
  menu.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
}

function _setPluginsFilterMenuOpen(open) {
  const menu = $("plugins-filter-menu");
  const btn = $("plugins-filter-btn");
  if (!menu || !btn) return;
  menu.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
}

let cachedUserPlugins = [];
let cachedMcpServers = [];
let cachedUserSkills = [];

function _switchPluginsSubView(view) {
  pluginsPageView = view;
  const dirEl = $("plugins-directory-view");
  const detEl = $("plugins-detail-view");
  const skillsEl = $("plugins-skills-view");
  if (dirEl) dirEl.hidden = view !== "directory";
  if (detEl) detEl.hidden = view !== "detail";
  if (skillsEl) skillsEl.hidden = view !== "skills";
  $("plugins-tab-directory")?.classList.toggle("is-active", view === "directory" || view === "detail");
  $("plugins-tab-directory")?.setAttribute("aria-selected", String(view === "directory" || view === "detail"));
  $("plugins-tab-skills")?.classList.toggle("is-active", view === "skills");
  $("plugins-tab-skills")?.setAttribute("aria-selected", String(view === "skills"));
  const searchEl = $("plugins-search");
  if (searchEl) {
    searchEl.placeholder = view === "skills" ? "Search skills" : "Search plugins";
    searchEl.setAttribute("aria-label", view === "skills" ? "Search skills" : "Search plugins");
  }
  const filterBtn = $("plugins-filter-btn");
  if (filterBtn) {
    filterBtn.setAttribute("aria-label", view === "skills" ? "Filter skills" : "Filter plugins");
    filterBtn.title = view === "skills" ? "Filter skills" : "Filter plugins";
  }
  if (view === "skills") renderSkillsView();
  if (view === "directory") renderPluginsDirectory();
}

function _createPluginRow(c) {
  const row = document.createElement("div");
  row.className = "plugin-row";

  const mainBtn = document.createElement("button");
  mainBtn.type = "button";
  mainBtn.className = "plugin-row-main";
  mainBtn.setAttribute("aria-label", `${c.name || c.provider} details`);

  const logo = document.createElement("div");
  logo.className = "plugin-logo";
  logo.innerHTML = _pluginIconHtml(c.provider);

  const meta = document.createElement("div");
  meta.className = "plugin-meta";
  const name = document.createElement("div");
  name.className = "plugin-name";
  name.textContent = c.name || c.provider;
  const desc = document.createElement("div");
  desc.className = "plugin-desc";
  desc.textContent = c.connected && c.account?.login ? `Connected as ${c.account.login}` : (c.description || "");
  meta.append(name, desc);
  mainBtn.append(logo, meta);

  const actBtn = document.createElement("button");
  actBtn.type = "button";
  actBtn.className = `plugin-plus-btn${c.connected ? " is-connected" : ""}`;
  actBtn.setAttribute("aria-label", c.connected ? `Manage ${c.name || c.provider}` : `Connect ${c.name || c.provider}`);
  actBtn.title = c.connected ? "Connected" : "Connect";
  actBtn.innerHTML = c.connected
    ? '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>'
    : '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 5v14M5 12h14"></path></svg>';

  actBtn.addEventListener("click", async e => {
    e.stopPropagation();
    if (c.connected) {
      openPluginDetail(c.provider);
    } else {
      await _initiatePluginConnect(c.provider);
    }
  });

  mainBtn.addEventListener("click", () => openPluginDetail(c.provider));

  row.append(mainBtn, actBtn);
  return row;
}

async function _initiatePluginConnect(provider) {
  _setPluginsStatus("Starting authorization…");
  try {
    const res = await fetch(`/api/connectors/${encodeURIComponent(provider)}/connect`, { method: "POST" }).then(r => r.json());
    if (res.authorize_url) {
      window.open(res.authorize_url, "_blank", "width=600,height=720");
      _setPluginsStatus(`Complete authorization in the opened ${CONNECTOR_LABELS[provider] || provider} window.`);
    } else if (res.user_code && res.verification_uri) {
      window.open(res.verification_uri, "_blank");
      _setPluginsStatus(`Open ${res.verification_uri} and enter code: ${res.user_code}`);
    } else {
      _setPluginsStatus(res.message || res.error || "OAuth credentials are not configured yet. Configure them in Settings → Developer.");
    }
  } catch {
    _setPluginsStatus("Failed to initiate plugin authorization.");
  }
}

function renderPluginsDirectory() {
  const host = $("plugins-directory-view");
  if (!host) return;
  const q = ($("plugins-search")?.value || "").trim().toLowerCase();
  const clearBtn = $("plugins-search-clear");
  if (clearBtn) clearBtn.hidden = !q;

  const filtered = cachedConnectors.filter(c => {
    if (pluginsPageFilter === "connected" && !c.connected) return false;
    if (pluginsPageFilter === "available" && c.connected) return false;
    if (!q) return true;
    const cat = PLUGIN_CATEGORY_MAP[c.provider]?.category || "";
    return (c.name || "").toLowerCase().includes(q)
      || (c.description || "").toLowerCase().includes(q)
      || (c.provider || "").toLowerCase().includes(q)
      || cat.toLowerCase().includes(q);
  });

  host.replaceChildren();
  const sections = [];
  if (q || pluginsPageFilter !== "all") {
    sections.push({ title: q ? "Search results" : (pluginsPageFilter === "connected" ? "Connected plugins" : "Available plugins"), items: filtered });
  } else {
    const connected = filtered.filter(c => c.connected);
    if (connected.length) sections.push({ title: "Connected plugins", items: connected });
    const popular = filtered.filter(c => PLUGIN_CATEGORY_MAP[c.provider]?.popular);
    if (popular.length) sections.push({ title: "Popular", items: popular });
    const byCat = new Map();
    for (const c of filtered) {
      const cat = PLUGIN_CATEGORY_MAP[c.provider]?.category || "Integrations";
      if (!byCat.has(cat)) byCat.set(cat, []);
      byCat.get(cat).push(c);
    }
    for (const [cat, items] of byCat.entries()) {
      sections.push({ title: cat, items });
    }
  }

  for (const sec of sections) {
    const sectionEl = document.createElement("div");
    sectionEl.className = "plugins-cat-section";
    const head = document.createElement("h2");
    head.className = "plugins-cat-head";
    head.innerHTML = `<span>${sec.title}</span><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 3.5l4.5 4.5L6 12.5"/></svg>`;
    const grid = document.createElement("div");
    grid.className = "plugins-grid";
    for (const item of sec.items) {
      grid.append(_createPluginRow(item));
    }
    sectionEl.append(head, grid);
    host.append(sectionEl);
  }

  const customFiltered = cachedUserPlugins.filter(p =>
    (!q || (p.name || "").toLowerCase().includes(q) || (p.description || "").toLowerCase().includes(q)) &&
    (pluginsPageFilter !== "connected" || p.enabled)
  );
  if (customFiltered.length) {
    const secEl = document.createElement("div");
    secEl.className = "plugins-cat-section";
    const head = document.createElement("h2");
    head.className = "plugins-cat-head";
    head.innerHTML = '<span>Custom plugins</span><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 3.5l4.5 4.5L6 12.5"/></svg>';
    const grid = document.createElement("div");
    grid.className = "plugins-grid";
    for (const p of customFiltered) {
      const row = document.createElement("div");
      row.className = "plugin-row";
      row.innerHTML = `<div class="plugin-logo">${PLUGIN_FALLBACK_ICON}</div><div class="plugin-meta"><div class="plugin-name"></div><div class="plugin-desc"></div></div>`;
      row.querySelector(".plugin-name").textContent = p.name;
      row.querySelector(".plugin-desc").textContent = p.description || `v${p.version} · ${p.source_type}`;
      const actBtn = document.createElement("button");
      actBtn.type = "button";
      actBtn.className = "plugin-plus-btn";
      actBtn.title = "Edit plugin";
      actBtn.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';
      actBtn.addEventListener("click", e => { e.stopPropagation(); openCreatePluginDialog(p); });
      row.addEventListener("click", () => openCreatePluginDialog(p));
      row.append(actBtn);
      grid.append(row);
    }
    secEl.append(head, grid);
    host.append(secEl);
  }

  const mcpFiltered = cachedMcpServers.filter(m =>
    (!q || (m.name || "").toLowerCase().includes(q) || (m.url || "").toLowerCase().includes(q)) &&
    (pluginsPageFilter !== "connected" || m.status === "connected")
  );
  if (mcpFiltered.length) {
    const secEl = document.createElement("div");
    secEl.className = "plugins-cat-section";
    const head = document.createElement("h2");
    head.className = "plugins-cat-head";
    head.innerHTML = '<span>MCP servers</span><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 3.5l4.5 4.5L6 12.5"/></svg>';
    const grid = document.createElement("div");
    grid.className = "plugins-grid";
    for (const m of mcpFiltered) {
      const row = document.createElement("div");
      row.className = "plugin-row";
      row.innerHTML = `<div class="plugin-logo">${PLUGIN_FALLBACK_ICON}</div><div class="plugin-meta"><div class="plugin-name"></div><div class="plugin-desc"></div></div>`;
      row.querySelector(".plugin-name").textContent = m.name;
      row.querySelector(".plugin-desc").textContent = `${m.transport.toUpperCase()} · ${m.status} · ${(m.tools || []).length} tools`;
      const actBtn = document.createElement("button");
      actBtn.type = "button";
      actBtn.className = "plugin-plus-btn";
      actBtn.title = "Reconnect MCP server";
      actBtn.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>';
      actBtn.addEventListener("click", async e => {
        e.stopPropagation();
        await fetch(`/api/mcp/servers/${encodeURIComponent(m.id)}/connect`, { method: "POST" });
        await openPluginsPage({ skipPush: true });
      });
      row.append(actBtn);
      grid.append(row);
    }
    secEl.append(head, grid);
    host.append(secEl);
  }
  if (!host.childElementCount) {
    host.textContent = pluginsLoadFailed ? "Directory unavailable." :
      q ? "No matching plugins found." : pluginsPageFilter === "connected" ? "No plugins connected yet." :
      "No plugins available. Use Add to create a plugin or add an MCP server.";
  }
}

function openPluginDetail(provider) {
  pluginsSelectedProvider = provider;
  const c = cachedConnectors.find(x => x.provider === provider);
  const detEl = $("plugins-detail-view");
  if (!c || !detEl) return;
  _switchPluginsSubView("detail");
  detEl.replaceChildren();

  const backBtn = document.createElement("button");
  backBtn.type = "button";
  backBtn.className = "plugins-back-btn";
  backBtn.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 3.5L5.5 8 10 12.5"/></svg><span>Back to Plugins</span>';
  backBtn.addEventListener("click", () => _switchPluginsSubView("directory"));

  const card = document.createElement("div");
  card.className = "plugin-detail-card";

  const head = document.createElement("div");
  head.className = "plugin-detail-head";
  const idWrap = document.createElement("div");
  idWrap.className = "plugin-detail-id";
  const logo = document.createElement("div");
  logo.className = "plugin-logo";
  logo.innerHTML = _pluginIconHtml(c.provider);
  const titleWrap = document.createElement("div");
  const h2 = document.createElement("h2");
  h2.textContent = c.name || c.provider;
  const pill = document.createElement("span");
  pill.className = "plugin-status-pill" + (c.connected ? " is-connected" : "");
  pill.textContent = c.connected ? "Connected" : "Available";
  h2.append(pill);
  const sub = document.createElement("div");
  sub.className = "plugin-detail-sub";
  sub.textContent = c.connected
    ? (c.account?.login ? `Connected as ${c.account.login}` : "Connected")
    : "Not connected";
  titleWrap.append(h2, sub);
  idWrap.append(logo, titleWrap);

  const actions = document.createElement("div");
  actions.className = "plugin-detail-actions";
  if (!c.connected) {
    const connBtn = document.createElement("button");
    connBtn.type = "button";
    connBtn.className = "action-btn retry-emphasis";
    connBtn.textContent = "Connect";
    connBtn.addEventListener("click", () => _initiatePluginConnect(c.provider));
    actions.append(connBtn);
  } else {
    const attachBtn = document.createElement("button");
    attachBtn.type = "button";
    attachBtn.className = "action-btn";
    attachBtn.textContent = "Attach resource";
    attachBtn.addEventListener("click", () => {
      closePluginsPage({ skipPush: true });
      openResourcePicker(c.provider);
    });
    const discBtn = document.createElement("button");
    discBtn.type = "button";
    discBtn.className = "action-btn";
    discBtn.textContent = "Disconnect";
    discBtn.addEventListener("click", async () => {
      await fetch(`/api/connectors/${encodeURIComponent(c.provider)}/disconnect`, { method: "POST" });
      await openPluginsPage({ skipPush: true, view: "detail", provider: c.provider });
    });
    actions.append(attachBtn, discBtn);
  }
  head.append(idWrap, actions);

  const overview = document.createElement("div");
  overview.className = "plugin-detail-section";
  overview.innerHTML = `<h3>About</h3><p>${c.description || "Connect this plugin to access authorized resources inside conversations."}</p>`;

  const perms = document.createElement("div");
  perms.className = "plugin-detail-section";
  perms.innerHTML = `<h3>Permissions &amp; Privacy</h3><p>ThinkFrame AI only accesses resources you explicitly authorize or attach. Access tokens are stored securely on the backend and never exposed to the browser.</p>`;
  if (Array.isArray(c.scopes) && c.scopes.length) {
    const details = document.createElement("details");
    details.className = "plugin-detail-scopes";
    const summary = document.createElement("summary");
    summary.textContent = "Technical OAuth scopes";
    const ul = document.createElement("ul");
    for (const sc of c.scopes) {
      const li = document.createElement("li");
      li.textContent = sc;
      ul.append(li);
    }
    details.append(summary, ul);
    perms.append(details);
  }

  card.append(head, overview, perms);
  detEl.append(backBtn, card);
}

function renderPluginsManageView() {
  const manEl = $("plugins-manage-view");
  if (!manEl) return;
  manEl.replaceChildren();

  const nativeBox = document.createElement("div");
  nativeBox.className = "plugins-native-section";
  nativeBox.innerHTML = '<h3>Native Capabilities (Always Active)</h3><p class="plugins-native-sub">Built into ThinkFrame AI automatically — no plugin installation required.</p>';
  const nativeGrid = document.createElement("div");
  nativeGrid.className = "plugins-native-grid";
  for (const cap of ["PDF & Word", "Excel & CSV", "PowerPoint", "Image & Charts", "File Analysis", "Web Search", "Code Execution", "Calculations"]) {
    const p = document.createElement("span");
    p.className = "plugins-native-pill";
    p.textContent = cap;
    nativeGrid.append(p);
  }
  nativeBox.append(nativeGrid);
  manEl.append(nativeBox);

  const advRow = document.createElement("div");
  advRow.className = "plugins-manage-row";
  advRow.style.marginBottom = "14px";
  advRow.innerHTML = '<div class="plugins-manage-info"><div><div class="plugin-name">Advanced custom plugin</div><div class="plugin-desc">Manually configure an external HTTP endpoint and JSON tool schema.</div></div></div>';
  const advBtn = document.createElement("button");
  advBtn.type = "button";
  advBtn.className = "action-btn";
  advBtn.textContent = "Configure manually";
  advBtn.addEventListener("click", () => openCreatePluginDialog());
  advRow.append(advBtn);
  manEl.append(advRow);

  const list = document.createElement("div");
  list.className = "plugins-manage-list";

  const connected = cachedConnectors.filter(c => c.connected);
  if (!connected.length) {
    const empty = document.createElement("div");
    empty.className = "plugins-status";
    empty.textContent = "No external integrations are currently connected. Return to the Plugins tab to connect an integration.";
    manEl.append(empty);
    return;
  }

  for (const c of connected) {
    const row = document.createElement("div");
    row.className = "plugins-manage-row";
    const info = document.createElement("div");
    info.className = "plugins-manage-info";
    const logo = document.createElement("div");
    logo.className = "plugin-logo";
    logo.innerHTML = _pluginIconHtml(c.provider);
    const meta = document.createElement("div");
    const name = document.createElement("div");
    name.className = "plugin-name";
    name.textContent = c.name || c.provider;
    const sub = document.createElement("div");
    sub.className = "plugin-desc";
    sub.textContent = c.account?.login ? `Connected as ${c.account.login}` : "Connected";
    meta.append(name, sub);
    info.append(logo, meta);

    const actions = document.createElement("div");
    actions.className = "plugins-manage-actions";
    const reconn = document.createElement("button");
    reconn.type = "button";
    reconn.className = "action-btn";
    reconn.textContent = "Reauthorize";
    reconn.addEventListener("click", () => _initiatePluginConnect(c.provider));
    const disc = document.createElement("button");
    disc.type = "button";
    disc.className = "action-btn";
    disc.textContent = "Disconnect";
    disc.addEventListener("click", async () => {
      await fetch(`/api/connectors/${encodeURIComponent(c.provider)}/disconnect`, { method: "POST" });
      await openPluginsPage({ skipPush: true, view: "manage" });
    });
    actions.append(reconn, disc);
    row.append(info, actions);
    list.append(row);
  }
  manEl.append(list);
}

function closePluginsPage(opts = {}) {
  ++pluginsLoad;
  const page = $("plugins-page");
  const mainEl = document.querySelector(".main");
  if (page) page.hidden = true;
  mainEl?.classList.remove("is-plugins-open");
  $("side-apps-btn")?.classList.remove("active");
  _setPluginsAddMenuOpen(false);
  _setPluginsFilterMenuOpen(false);
  if (!opts.skipPush && (window.location.pathname === "/plugins" || window.location.pathname === "/apps")) {
    const targetUrl = state.selected ? `/c/${encodeURIComponent(state.selected)}` : "/";
    window.history.pushState({}, "", targetUrl);
  }
}

function renderSkillsView() {
  const host = $("plugins-skills-view");
  if (!host) return;
  const q = ($("plugins-search")?.value || "").trim().toLowerCase();
  const filtered = cachedUserSkills.filter(sk =>
    !q || (sk.name || "").toLowerCase().includes(q) || (sk.description || "").toLowerCase().includes(q)
  );
  host.replaceChildren();

  const bar = document.createElement("div");
  bar.className = "skills-toolbar";
  const note = document.createElement("span");
  note.className = "confirm-dialog-note";
  note.textContent = "Skills use SKILL.md format and are matched automatically or via @mention.";
  const btnWrap = document.createElement("div");
  btnWrap.style.display = "flex";
  btnWrap.style.gap = "8px";
  const importBtn = document.createElement("button");
  importBtn.type = "button";
  importBtn.className = "action-btn";
  importBtn.textContent = "Import SKILL.md";
  importBtn.addEventListener("click", () => openSkillEditorDialog());
  const createBtn = document.createElement("button");
  createBtn.type = "button";
  createBtn.className = "action-btn retry-emphasis";
  createBtn.textContent = "Create skill";
  createBtn.addEventListener("click", () => selectComposerCapability("skill_creator", "help me create a skill"));
  btnWrap.append(importBtn, createBtn);
  bar.append(note, btnWrap);
  host.append(bar);

  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "plugins-status";
    empty.textContent = q ? "No matching skills found." : "No skills installed yet. Create a skill or import a SKILL.md file.";
    host.append(empty);
    return;
  }

  const list = document.createElement("div");
  list.className = "skills-list";
  for (const sk of filtered) {
    const row = document.createElement("div");
    row.className = "skill-row";
    const info = document.createElement("div");
    info.className = "settings-plugin-info";
    const logo = document.createElement("div");
    logo.className = "settings-plugin-logo";
    logo.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3z"/></svg>';
    const meta = document.createElement("div");
    meta.className = "settings-plugin-meta";
    const name = document.createElement("div");
    name.className = "settings-plugin-name";
    name.textContent = sk.name;
    const desc = document.createElement("div");
    desc.className = "settings-plugin-sub";
    desc.textContent = sk.description || "SKILL.md instruction module";
    meta.append(name, desc);
    info.append(logo, meta);

    const actions = document.createElement("div");
    actions.className = "settings-plugin-actions";
    const useBtn = document.createElement("button");
    useBtn.type = "button";
    useBtn.className = "action-btn";
    useBtn.textContent = "Use in chat";
    useBtn.addEventListener("click", () => {
      closePluginsPage({ skipPush: true });
      const tag = /\s/.test(sk.name) ? `@"${sk.name}" ` : `@${sk.name} `;
      if (input) {
        input.value = (input.value ? input.value.replace(/\s+$/, "") + " " : "") + tag;
        resizeInput();
        updateControls();
        input.focus();
      }
    });
    const exportBtn = document.createElement("button");
    exportBtn.type = "button";
    exportBtn.className = "action-btn";
    exportBtn.textContent = "Export .md";
    exportBtn.addEventListener("click", () => {
      const blob = new Blob([sk.content_md || `# ${sk.name}\n\n${sk.description || ""}`], { type: "text/markdown;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${(sk.name || "skill").toLowerCase().replace(/[^a-z0-9]+/g, "-")}.skill.md`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "action-btn";
    toggleBtn.textContent = sk.enabled ? "Enabled" : "Disabled";
    toggleBtn.addEventListener("click", async () => {
      await fetch(`/api/skills/${encodeURIComponent(sk.id)}/toggle`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !sk.enabled })
      });
      await openPluginsPage({ skipPush: true, view: "skills" });
    });
    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "action-btn";
    editBtn.textContent = "Edit";
    editBtn.addEventListener("click", () => openSkillEditorDialog(sk));
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "action-btn";
    delBtn.textContent = "Remove";
    delBtn.addEventListener("click", async () => {
      if (!(await showConfirmDialog({ title: "Remove skill?", message: `Remove skill "${sk.name}"?`, confirmLabel: "Remove", danger: true }))) return;
      await fetch(`/api/skills/${encodeURIComponent(sk.id)}`, { method: "DELETE" });
      await openPluginsPage({ skipPush: true, view: "skills" });
    });
    actions.append(useBtn, exportBtn, toggleBtn, editBtn, delBtn);
    row.append(info, actions);
    list.append(row);
  }
  host.append(list);
}

let editingPluginId = null;
function openCreatePluginDialog(existing = null) {
  const dlg = $("create-plugin-dialog");
  if (!dlg) return;
  editingPluginId = existing?.id || null;
  if ($("create-plugin-title")) $("create-plugin-title").textContent = existing ? "Edit plugin" : "Create plugin";
  if ($("cp-name")) $("cp-name").value = existing?.name || "";
  if ($("cp-version")) $("cp-version").value = existing?.version || "1.0.0";
  if ($("cp-author")) $("cp-author").value = existing?.author || "User";
  if ($("cp-icon")) $("cp-icon").value = existing?.icon || "plug";
  if ($("cp-desc")) $("cp-desc").value = existing?.description || "";
  if ($("cp-endpoint")) $("cp-endpoint").value = existing?.endpoint_url || "";
  if ($("cp-auth")) $("cp-auth").value = existing?.auth_type || "none";
  if ($("cp-secret")) $("cp-secret").value = "";
  if ($("cp-secret-wrap")) $("cp-secret-wrap").hidden = ($("cp-auth")?.value || "none") === "none";
  if ($("cp-tools")) $("cp-tools").value = existing?.tools?.length ? JSON.stringify(existing.tools, null, 2) : "[]";
  if ($("cp-error")) $("cp-error").hidden = true;
  if (!dlg.open) dlg.showModal();
}

let pendingArchiveFile = null;
function openUploadArchiveDialog() {
  const dlg = $("upload-archive-dialog");
  if (!dlg) return;
  pendingArchiveFile = null;
  if ($("ua-file")) $("ua-file").value = "";
  if ($("ua-preview")) $("ua-preview").hidden = true;
  if ($("ua-error")) $("ua-error").hidden = true;
  if ($("ua-install-btn")) $("ua-install-btn").disabled = true;
  if (!dlg.open) dlg.showModal();
}

function openAddMcpDialog() {
  const dlg = $("add-mcp-dialog");
  if (!dlg) return;
  if ($("mcp-name")) $("mcp-name").value = "";
  if ($("mcp-transport")) $("mcp-transport").value = "http";
  if ($("mcp-url")) $("mcp-url").value = "";
  if ($("mcp-cmd")) $("mcp-cmd").value = "";
  if ($("mcp-args")) $("mcp-args").value = "";
  if ($("mcp-authorized")) $("mcp-authorized").checked = false;
  if ($("mcp-auth-type")) $("mcp-auth-type").value = "none";
  if ($("mcp-token")) $("mcp-token").value = "";
  if ($("mcp-url-wrap")) $("mcp-url-wrap").hidden = false;
  if ($("mcp-stdio-wrap")) $("mcp-stdio-wrap").hidden = true;
  if ($("mcp-authz-wrap")) $("mcp-authz-wrap").hidden = true;
  if ($("mcp-token-wrap")) $("mcp-token-wrap").hidden = true;
  if ($("mcp-error")) $("mcp-error").hidden = true;
  if (!dlg.open) dlg.showModal();
}

let editingSkillId = null;
function openSkillEditorDialog(existing = null) {
  const dlg = $("skill-editor-dialog");
  if (!dlg) return;
  editingSkillId = existing?.id || null;
  if ($("skill-editor-title")) $("skill-editor-title").textContent = existing ? "Edit skill" : "Create skill";
  if ($("sk-name")) $("sk-name").value = existing?.name || "";
  if ($("sk-triggers")) $("sk-triggers").value = (existing?.triggers || []).join(", ");
  if ($("sk-desc")) $("sk-desc").value = existing?.description || "";
  if ($("sk-md")) $("sk-md").value = existing?.content_md || "";
  if ($("sk-error")) $("sk-error").hidden = true;
  if (!dlg.open) dlg.showModal();
}

let pluginsLoad = 0;
let pluginsLoadFailed = false;
async function openPluginsPage(opts = {}) {
  const load = ++pluginsLoad;
  const page = $("plugins-page");
  const mainEl = document.querySelector(".main");
  if (!page) return openSettingsDialog("integrations");
  closeFloatingMenus();
  closeSettingsPage({ skipPush: true });
  page.hidden = false;
  mainEl?.classList.add("is-plugins-open");
  $("side-apps-btn")?.classList.add("active");
  if (!opts.skipPush && window.location.pathname !== "/plugins") {
    window.history.pushState({ plugins: true }, "", "/plugins");
  }
  _setPluginsStatus("");
  const dirEl = $("plugins-directory-view");
  pluginsLoadFailed = false;
  _switchPluginsSubView("directory");
  dirEl.textContent = "Loading plugins…";
  try {
    const results = await Promise.allSettled(["connectors", "plugins", "skills"].map(async key => {
      const data = await api("/api/" + key);
      if (!Array.isArray(data?.[key]) || (key === "plugins" && !Array.isArray(data.mcp_servers))) {
        throw new Error("Unexpected directory response.");
      }
      return data;
    }));
    if (load !== pluginsLoad || page.hidden) return;
    const [connRes, plugRes, skillRes] = results.map(r => r.value || {});
    cachedConnectors = connRes.connectors || [];
    cachedUserPlugins = plugRes.plugins || [];
    cachedMcpServers = plugRes.mcp_servers || [];
    cachedUserSkills = skillRes.skills || [];
    pluginsLoadFailed = results.slice(0, 2).some(r => r.status === "rejected");
    const errors = results.flatMap((r, i) => r.status === "fulfilled" ? [] :
      [["Connectors","Plugins","Skills"][i] + ([401,403].includes(r.reason?.httpStatus) ? " access denied." : " failed to load.")]);
    if (errors.length) {
      _setPluginsStatus(errors.join(" "));
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "action-btn";
      retry.textContent = "Retry";
      retry.onclick = () => openPluginsPage({...opts, skipPush:true});
      $("plugins-status").append(retry);
    }
    if (opts.view === "detail" && opts.provider) {
      openPluginDetail(opts.provider);
    } else if (opts.view === "skills") {
      _switchPluginsSubView("skills");
    } else {
      _switchPluginsSubView("directory");
    }
  } catch (err) {
    if (load !== pluginsLoad || page.hidden) return;
    _setPluginsStatus("Unable to display plugins.");
    dirEl.hidden = false;
    if (dirEl) {
      dirEl.replaceChildren();
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "action-btn";
      retryBtn.textContent = "Retry";
      retryBtn.addEventListener("click", () => openPluginsPage({ skipPush: true }));
      dirEl.append(retryBtn);
    }
  }
}

function openAppsDirectory() {
  return openPluginsPage();
}

$("plugins-open-sidebar")?.addEventListener("click", () => setSidebar(true));
$("plugins-back-btn")?.addEventListener("click", () => closePluginsPage());
$("plugins-search")?.addEventListener("input", () => {
  if (pluginsPageView === "skills") renderSkillsView();
  else renderPluginsDirectory();
});
$("plugins-search-clear")?.addEventListener("click", () => {
  const inp = $("plugins-search");
  if (inp) {
    inp.value = "";
    inp.focus();
  }
  if (pluginsPageView === "skills") renderSkillsView();
  else renderPluginsDirectory();
});
$("plugins-tab-directory")?.addEventListener("click", () => _switchPluginsSubView("directory"));
$("plugins-tab-skills")?.addEventListener("click", () => _switchPluginsSubView("skills"));
$("plugins-manage-link")?.addEventListener("click", () => {
  closePluginsPage({ skipPush: true });
  openSettingsDialog("integrations");
});

$("plugins-add-btn")?.addEventListener("click", e => {
  e.stopPropagation();
  const menu = $("plugins-add-menu");
  if (!menu) return;
  _setPluginsFilterMenuOpen(false);
  _setPluginsAddMenuOpen(menu.hidden);
  if (!menu.hidden) menu.querySelector("button")?.focus();
});
$("plugins-add-create")?.addEventListener("click", () => {
  _setPluginsAddMenuOpen(false);
  selectComposerCapability("plugin_creator", "help me create a plugin");
});

const _CAP_META = {
  plugin_creator: {
    label: "Plugin Creator",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1.5"></rect><rect x="3" y="14" width="7" height="7" rx="1.5"></rect><rect x="14" y="14" width="7" height="7" rx="1.5"></rect><path d="M17.5 3v6M14.5 6h6"></path></svg>',
  },
  skill_creator: {
    label: "Skill Creator",
    icon: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3z"/></svg>',
  },
};

function clearComposerCapability() {
  state.selectedCapability = null;
  const pill = $("composer-cap-pill");
  if (pill) {
    pill.hidden = true;
    pill.replaceChildren();
  }
}

function selectComposerCapability(cap, prefillText = "") {
  const meta = _CAP_META[cap];
  if (!meta) return;
  closePluginsPage();
  closeSettingsPage({ skipPush: true });
  newChat();
  state.selectedCapability = cap;
  const pill = $("composer-cap-pill");
  if (pill) {
    pill.innerHTML = `${meta.icon}<span>${meta.label}</span><span class="composer-cap-x" aria-hidden="true">×</span>`;
    pill.hidden = false;
  }
  if (input) {
    input.value = prefillText || "";
    resizeInput();
    updateControls();
    input.focus();
    const len = input.value.length;
    input.setSelectionRange(len, len);
  }
}

$("composer-cap-pill")?.addEventListener("click", () => {
  clearComposerCapability();
  input?.focus();
});

function openPluginPreviewDialog(pkg) {
  const dlg = $("plugin-preview-dialog");
  const body = $("plugin-preview-body");
  if (!dlg || !body || !pkg) return;
  if ($("plugin-preview-title")) $("plugin-preview-title").textContent = `${pkg.name || "Plugin"} (v${pkg.version || "1.0.0"})`;
  body.replaceChildren();

  const desc = document.createElement("p");
  desc.textContent = String(pkg.description || "").replace(/\*\*([^*]+)\*\*/g, "$1").replace(/\*([^*]+)\*/g, "$1").replace(/`([^`]+)`/g, "$1");
  body.append(desc);

  const val = pkg.validation || {};
  const stateLabels = {
    draft: "Draft",
    schema_validated: "Schema validated",
    implementation_validated: "Implementation validated",
    requires_authentication: "Requires authentication",
    requires_configuration: "Requires configuration",
    ready_to_install: "Ready to install",
    installed: "Installed",
    connected: "Connected",
    execution_verified: "Execution verified",
  };
  const statusDiv = document.createElement("div");
  statusDiv.className = "plugin-preview-section";
  statusDiv.innerHTML = `<strong>Status:</strong> ${stateLabels[val.lifecycle_state] || "Ready to install"}` + (pkg.auth_label ? `<div class="plugin-pkg-meta">${pkg.auth_label}</div>` : "");
  body.append(statusDiv);

  const toolsSec = document.createElement("div");
  toolsSec.className = "plugin-preview-section";
  const toolsH = document.createElement("div");
  toolsH.innerHTML = `<strong>Tools (${(pkg.tools || []).length}):</strong>`;
  const ul = document.createElement("ul");
  ul.className = "plugin-preview-tools";
  for (const t of (pkg.tools || [])) {
    const li = document.createElement("li");
    const reqArgs = (t.input_schema?.required || []).join(", ");
    li.innerHTML = `<code>${t.name}</code> — ${t.description || ""}` + (reqArgs ? ` <span class="plugin-pkg-meta">(inputs: ${reqArgs})</span>` : "");
    ul.append(li);
  }
  toolsSec.append(toolsH, ul);
  body.append(toolsSec);

  const permsSec = document.createElement("div");
  permsSec.className = "plugin-preview-section";
  permsSec.innerHTML = `<strong>Permissions:</strong> ${(pkg.permissions || []).map(p => `<code>${p}</code>`).join(" ") || "None"}`;
  body.append(permsSec);

  if (Array.isArray(pkg.skills) && pkg.skills.length) {
    const skSec = document.createElement("div");
    skSec.className = "plugin-preview-section";
    skSec.innerHTML = `<strong>Supporting Skills (${pkg.skills.length}):</strong> ${pkg.skills.map(s => s.name).join(", ")}`;
    body.append(skSec);
  }

  const adv = document.createElement("details");
  adv.className = "plugin-detail-scopes";
  const sum = document.createElement("summary");
  sum.textContent = "Advanced: Technical Manifest (JSON)";
  const pre = document.createElement("pre");
  pre.className = "plugin-preview-pre";
  pre.textContent = JSON.stringify(pkg.files?.["manifest.json"] ? JSON.parse(pkg.files["manifest.json"]) : pkg, null, 2);
  adv.append(sum, pre);
  body.append(adv);
  if (!dlg.open) dlg.showModal();
}

function renderPluginRequirementsCard(entry, reqInfo) {
  if (!entry?.artifactList || !reqInfo || !Array.isArray(reqInfo.options)) return;
  entry.artifactList.querySelectorAll(".plugin-req-card").forEach(el => el.remove());
  const card = document.createElement("div");
  card.className = "plugin-pkg-card plugin-req-card";

  const title = document.createElement("div");
  title.className = "plugin-pkg-title";
  title.innerHTML = `${_CAP_META.plugin_creator.icon}<span>${reqInfo.service_label || "Plugin"} Capabilities</span>` +
    (reqInfo.connected ? '<span class="plugin-status-pill is-connected">Connected</span>' : '<span class="plugin-status-pill">Not connected</span>');
  card.append(title);

  if (reqInfo.auth_label) {
    const authNote = document.createElement("div");
    authNote.className = "plugin-pkg-meta";
    authNote.textContent = reqInfo.auth_label;
    card.append(authNote);
  }

  const optsWrap = document.createElement("div");
  optsWrap.className = "plugin-req-options";
  for (const opt of reqInfo.options) {
    const lbl = document.createElement("label");
    lbl.className = "plugin-req-opt";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = opt.id;
    cb.checked = Boolean(opt.checked);
    const span = document.createElement("span");
    span.textContent = opt.label;
    lbl.append(cb, span);
    optsWrap.append(lbl);
  }
  card.append(optsWrap);

  const actions = document.createElement("div");
  actions.className = "plugin-pkg-actions";
  const genBtn = document.createElement("button");
  genBtn.type = "button";
  genBtn.className = "action-btn retry-emphasis";
  genBtn.textContent = `Create ${reqInfo.service_label || ""} plugin`.trim();
  genBtn.addEventListener("click", () => {
    const selected = [...optsWrap.querySelectorAll("input[type=checkbox]:checked")].map(el => el.value);
    if (!selected.length) return status("Select at least one capability.", true);
    const labels = reqInfo.options.filter(o => selected.includes(o.id)).map(o => o.label);
    state.pendingPluginRequirementSelection = { service: reqInfo.service, capabilities: selected };
    if (input) {
      input.value = `Create a ${reqInfo.service_label || reqInfo.service} plugin with: ${labels.join(", ")}`;
      resizeInput();
      updateControls();
      $("composer").requestSubmit();
    }
  });
  actions.append(genBtn);
  card.append(actions);
  entry.artifactList.append(card);
  entry.artifactList.hidden = false;
}

function renderPluginPackageCard(entry, pkg) {
  if (!entry?.artifactList || !pkg) return;
  const existing = entry.artifactList.querySelector(`.plugin-pkg-card[data-pkg-id="${CSS.escape(pkg.id || pkg.name || "")}"]`);
  if (existing) existing.remove();

  const card = document.createElement("div");
  card.className = "plugin-pkg-card";
  card.dataset.pkgId = pkg.id || pkg.name || "";

  const stateLabels = {
    draft: "Draft",
    schema_validated: "Schema validated",
    implementation_validated: "Implementation validated",
    requires_authentication: "Requires auth",
    requires_configuration: "Requires config",
    ready_to_install: "Ready to install",
    installed: "Installed",
    connected: "Connected",
    execution_verified: "Execution verified",
  };
  const lc = pkg.validation?.lifecycle_state || "ready_to_install";

  const head = document.createElement("div");
  head.className = "plugin-pkg-head";
  const info = document.createElement("div");
  const title = document.createElement("div");
  title.className = "plugin-pkg-title";
  const iconHtml = pkg.service ? _pluginIconHtml(pkg.service) : _CAP_META.plugin_creator.icon;
  title.innerHTML = `${iconHtml}<span>${pkg.name}</span><span class="plugin-status-pill">v${pkg.version || "1.0.0"}</span><span class="plugin-status-pill${lc === "ready_to_install" || lc === "execution_verified" ? " is-connected" : ""}">${stateLabels[lc] || "Ready to install"}</span>`;
  const meta = document.createElement("div");
  meta.className = "plugin-pkg-meta";
  meta.textContent = `${(pkg.tools || []).length} tool(s) · ${(pkg.skills || []).length} skill(s)` + (pkg.auth_label ? ` · ${pkg.auth_label}` : "");
  info.append(title, meta);
  head.append(info);

  const perms = document.createElement("div");
  perms.className = "plugin-pkg-perms";
  for (const p of (pkg.permissions || [])) {
    const tag = document.createElement("span");
    tag.className = "plugin-pkg-perm";
    tag.textContent = p;
    perms.append(tag);
  }

  const actions = document.createElement("div");
  actions.className = "plugin-pkg-actions";
  const prevBtn = document.createElement("button");
  prevBtn.type = "button";
  prevBtn.className = "action-btn";
  prevBtn.textContent = "Preview";
  prevBtn.addEventListener("click", () => openPluginPreviewDialog(pkg));

  const instBtn = document.createElement("button");
  instBtn.type = "button";
  instBtn.className = "action-btn retry-emphasis";
  instBtn.textContent = "Install plugin";
  instBtn.addEventListener("click", async () => {
    instBtn.disabled = true;
    instBtn.textContent = "Installing…";
    try {
      const resp = await fetch("/api/plugins/creator/install", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ package: pkg }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Installation failed");
      instBtn.textContent = "Installed";
      const pills = card.querySelectorAll(".plugin-status-pill");
      if (pills.length > 1) {
        pills[pills.length - 1].textContent = "Installed";
        pills[pills.length - 1].classList.add("is-connected");
      }
      mentionCatalogLoaded = false;
      await _ensureMentionCatalog();
      status(`Installed plugin "${data.plugin.name}".`);
    } catch (err) {
      instBtn.disabled = false;
      instBtn.textContent = "Install plugin";
      status(err.message, true);
    }
  });

  if (pkg.service && pkg.connection_status === "not_connected") {
    const connBtn = document.createElement("button");
    connBtn.type = "button";
    connBtn.className = "action-btn";
    connBtn.textContent = `Connect ${pkg.service}`;
    connBtn.addEventListener("click", () => _initiatePluginConnect(pkg.service));
    actions.append(connBtn);
  }

  const dlBtn = document.createElement("button");
  dlBtn.type = "button";
  dlBtn.className = "action-btn";
  dlBtn.textContent = "Download archive";
  dlBtn.addEventListener("click", async () => {
    const resp = await fetch("/api/plugins/creator/archive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ package: pkg }),
    });
    if (!resp.ok) return status("Failed to build archive.", true);
    const blob = await resp.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${(pkg.name || "plugin").toLowerCase().replace(/[^a-z0-9]+/g, "-")}.zip`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  actions.prepend(prevBtn, instBtn);
  actions.append(dlBtn);
  card.append(head, perms, actions);
  entry.artifactList.append(card);
  entry.artifactList.hidden = false;
}

function renderSkillDraftCard(entry, draft) {
  if (!entry?.artifactList || !draft) return;
  entry.artifactList.querySelectorAll(".skill-draft-card").forEach(el => el.remove());
  const card = document.createElement("div");
  card.className = "plugin-pkg-card skill-draft-card";
  const title = document.createElement("div");
  title.className = "plugin-pkg-title";
  title.innerHTML = `${_CAP_META.skill_creator.icon}<span>${draft.name}</span><span class="plugin-status-pill">SKILL.md</span>`;
  const meta = document.createElement("div");
  meta.className = "plugin-pkg-meta";
  meta.textContent = draft.description || "";
  const actions = document.createElement("div");
  actions.className = "plugin-pkg-actions";
  const instBtn = document.createElement("button");
  instBtn.type = "button";
  instBtn.className = "action-btn retry-emphasis";
  instBtn.textContent = "Install skill";
  instBtn.addEventListener("click", async () => {
    instBtn.disabled = true;
    instBtn.textContent = "Installing…";
    try {
      const resp = await fetch("/api/skills", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(draft),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Failed to install skill");
      instBtn.textContent = "Installed";
      const pills = card.querySelectorAll(".plugin-status-pill");
      if (pills.length > 1) {
        pills[pills.length - 1].textContent = "Installed";
        pills[pills.length - 1].classList.add("is-connected");
      }
      mentionCatalogLoaded = false;
      await _ensureMentionCatalog();
      status(`Installed skill "${data.skill.name}".`);
    } catch (err) {
      instBtn.disabled = false;
      instBtn.textContent = "Install skill";
      status(err.message, true);
    }
  });
  const expBtn = document.createElement("button");
  expBtn.type = "button";
  expBtn.className = "action-btn";
  expBtn.textContent = "Export .md";
  expBtn.addEventListener("click", () => {
    const blob = new Blob([draft.content_md || ""], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${(draft.name || "skill").toLowerCase().replace(/[^a-z0-9]+/g, "-")}.skill.md`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  actions.append(instBtn, expBtn);
  card.append(title, meta, actions);
  entry.artifactList.append(card);
  entry.artifactList.hidden = false;
}
$("plugins-add-upload")?.addEventListener("click", () => {
  _setPluginsAddMenuOpen(false);
  openUploadArchiveDialog();
});
$("plugins-add-mcp")?.addEventListener("click", () => {
  _setPluginsAddMenuOpen(false);
  openAddMcpDialog();
});

$("cp-auth")?.addEventListener("change", () => {
  if ($("cp-secret-wrap")) $("cp-secret-wrap").hidden = $("cp-auth").value === "none";
});
$("cp-export-btn")?.addEventListener("click", () => {
  const manifest = {
    schema_version: "thinkframe-plugin-v1",
    name: ($("cp-name")?.value || "My Plugin").trim(),
    version: ($("cp-version")?.value || "1.0.0").trim(),
    author: ($("cp-author")?.value || "User").trim(),
    description: ($("cp-desc")?.value || "").trim(),
    endpoint_url: ($("cp-endpoint")?.value || "").trim(),
    auth_type: $("cp-auth")?.value || "none",
    tools: JSON.parse($("cp-tools")?.value || "[]")
  };
  const blob = new Blob([JSON.stringify(manifest, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${manifest.name.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "plugin"}-manifest.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});
$("cp-save-btn")?.addEventListener("click", async () => {
  const errEl = $("cp-error");
  try {
    const toolsParsed = JSON.parse(($("cp-tools")?.value || "[]").trim() || "[]");
    const payload = {
      name: $("cp-name")?.value || "",
      version: $("cp-version")?.value || "1.0.0",
      author: $("cp-author")?.value || "User",
      icon: $("cp-icon")?.value || "plug",
      description: $("cp-desc")?.value || "",
      endpoint_url: $("cp-endpoint")?.value || "",
      auth_type: $("cp-auth")?.value || "none",
      auth_secret: $("cp-secret")?.value || "",
      tools: toolsParsed
    };
    const url = editingPluginId ? `/api/plugins/${encodeURIComponent(editingPluginId)}` : "/api/plugins";
    const method = editingPluginId ? "PUT" : "POST";
    const resp = await fetch(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to save plugin");
    $("create-plugin-dialog")?.close();
    await openPluginsPage({ skipPush: true });
    status(`Plugin "${data.plugin.name}" saved.`);
  } catch (err) {
    if (errEl) { errEl.hidden = false; errEl.textContent = err.message; }
  }
});

async function _handleArchiveFile(file) {
  const prev = $("ua-preview");
  const errEl = $("ua-error");
  const btn = $("ua-install-btn");
  if (!file) return;
  pendingArchiveFile = file;
  if (errEl) errEl.hidden = true;
  if (prev) { prev.hidden = false; prev.textContent = `Validating ${file.name}…`; }
  if (btn) btn.disabled = true;
  try {
    const fd = new FormData();
    fd.append("file", file);
    const resp = await fetch("/api/plugins/archive/inspect", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Invalid plugin archive");
    if (prev) {
      prev.textContent = `Valid archive: ${data.manifest.name} (v${data.manifest.version || "1.0.0"}) · ${data.entry_count} files`;
    }
    if (btn) btn.disabled = false;
  } catch (err) {
    if (prev) prev.hidden = true;
    if (errEl) { errEl.hidden = false; errEl.textContent = err.message; }
  }
}

$("ua-dropzone")?.addEventListener("click", () => $("ua-file")?.click());
$("ua-dropzone")?.addEventListener("dragover", e => { e.preventDefault(); $("ua-dropzone").classList.add("is-dragover"); });
$("ua-dropzone")?.addEventListener("dragleave", () => $("ua-dropzone").classList.remove("is-dragover"));
$("ua-dropzone")?.addEventListener("drop", e => {
  e.preventDefault();
  $("ua-dropzone").classList.remove("is-dragover");
  const f = e.dataTransfer?.files?.[0];
  if (f) _handleArchiveFile(f);
});
$("ua-file")?.addEventListener("change", () => {
  const f = $("ua-file")?.files?.[0];
  if (f) _handleArchiveFile(f);
});
$("ua-install-btn")?.addEventListener("click", async () => {
  if (!pendingArchiveFile) return;
  const errEl = $("ua-error");
  try {
    const fd = new FormData();
    fd.append("file", pendingArchiveFile);
    const resp = await fetch("/api/plugins/archive/install", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Install failed");
    $("upload-archive-dialog")?.close();
    await openPluginsPage({ skipPush: true });
    status(`Installed plugin "${data.plugin.name}".`);
  } catch (err) {
    if (errEl) { errEl.hidden = false; errEl.textContent = err.message; }
  }
});

$("mcp-transport")?.addEventListener("change", () => {
  const isStdio = $("mcp-transport").value === "stdio";
  if ($("mcp-url-wrap")) $("mcp-url-wrap").hidden = isStdio;
  if ($("mcp-stdio-wrap")) $("mcp-stdio-wrap").hidden = !isStdio;
  if ($("mcp-authz-wrap")) $("mcp-authz-wrap").hidden = !isStdio;
});
$("mcp-auth-type")?.addEventListener("change", () => {
  if ($("mcp-token-wrap")) $("mcp-token-wrap").hidden = $("mcp-auth-type").value === "none";
});
$("mcp-save-btn")?.addEventListener("click", async () => {
  const errEl = $("mcp-error");
  try {
    const payload = {
      name: $("mcp-name")?.value || "",
      transport: $("mcp-transport")?.value || "http",
      url: $("mcp-url")?.value || "",
      command: $("mcp-cmd")?.value || "",
      args: $("mcp-args")?.value || "",
      authorized: Boolean($("mcp-authorized")?.checked),
      auth_type: $("mcp-auth-type")?.value || "none",
      auth_token: $("mcp-token")?.value || "",
      auto_connect: true
    };
    const resp = await fetch("/api/mcp/servers", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to add MCP server");
    $("add-mcp-dialog")?.close();
    await openPluginsPage({ skipPush: true });
    status(data.server.status === "connected" ? `Connected MCP server "${data.server.name}" (${(data.server.tools || []).length} tools).` : `Added MCP server "${data.server.name}".`);
  } catch (err) {
    if (errEl) { errEl.hidden = false; errEl.textContent = err.message; }
  }
});

$("sk-import-file")?.addEventListener("change", async () => {
  const f = $("sk-import-file")?.files?.[0];
  if (!f) return;
  const txt = await f.text();
  if ($("sk-md")) $("sk-md").value = txt;
});
$("sk-save-btn")?.addEventListener("click", async () => {
  const errEl = $("sk-error");
  try {
    const payload = {
      name: $("sk-name")?.value || "",
      triggers: $("sk-triggers")?.value || "",
      description: $("sk-desc")?.value || "",
      content_md: $("sk-md")?.value || ""
    };
    const url = editingSkillId ? `/api/skills/${encodeURIComponent(editingSkillId)}` : "/api/skills";
    const method = editingSkillId ? "PUT" : "POST";
    const resp = await fetch(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to save skill");
    $("skill-editor-dialog")?.close();
    await openPluginsPage({ skipPush: true, view: "skills" });
    status(`Saved skill "${data.skill.name}".`);
  } catch (err) {
    if (errEl) { errEl.hidden = false; errEl.textContent = err.message; }
  }
});

$("plugins-filter-btn")?.addEventListener("click", e => {
  e.stopPropagation();
  const menu = $("plugins-filter-menu");
  if (!menu) return;
  _setPluginsAddMenuOpen(false);
  _setPluginsFilterMenuOpen(menu.hidden);
});
document.querySelectorAll("[data-plugins-filter]").forEach(btn => {
  btn.addEventListener("click", () => {
    pluginsPageFilter = btn.dataset.pluginsFilter || "all";
    document.querySelectorAll("[data-plugins-filter]").forEach(b => b.setAttribute("aria-checked", String(b === btn)));
    _setPluginsFilterMenuOpen(false);
    _switchPluginsSubView("directory");
  });
});

document.addEventListener("click", e => {
  const addM = $("plugins-add-menu");
  const addB = $("plugins-add-btn");
  if (addM && !addM.hidden && !addM.contains(e.target) && !addB?.contains(e.target)) _setPluginsAddMenuOpen(false);
  const filM = $("plugins-filter-menu");
  const filB = $("plugins-filter-btn");
  if (filM && !filM.hidden && !filM.contains(e.target) && !filB?.contains(e.target)) _setPluginsFilterMenuOpen(false);
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") {
    if ($("plugins-add-menu") && !$("plugins-add-menu").hidden) {
      _setPluginsAddMenuOpen(false);
      $("plugins-add-btn")?.focus();
    }
    if ($("plugins-filter-menu") && !$("plugins-filter-menu").hidden) _setPluginsFilterMenuOpen(false);
  }
});

$("plus-open-integrations")?.addEventListener("click", () => {
  setPlusMenuOpen(false);
  openPluginsPage();
});

$("menu-open-workspace")?.addEventListener("click", () => { setHeaderMoreOpen(false); openWorkspaceModal(); });
$("side-workspace-btn")?.addEventListener("click", () => {
  if (matchMedia("(max-width: 900px)").matches) setSidebar(false);
  openWorkspaceModal();
});
$("side-apps-btn")?.addEventListener("click", () => {
  if (matchMedia("(max-width: 900px)").matches) setSidebar(false);
  openPluginsPage();
});
$("plus-open-workspace")?.addEventListener("click", () => { setPlusMenuOpen(false); openWorkspaceModal(); });
$("plus-connect-github")?.addEventListener("click", () => { setPlusMenuOpen(false); openWorkspaceModal(); });
$("settings-open-workspace")?.addEventListener("click", () => { closeSettingsPage({ skipPush: true }); openWorkspaceModal(); });
$("menu-open-telemetry")?.addEventListener("click", () => {
  setHeaderMoreOpen(false);
  openTelemetryModal();
});

// === Sidebar Redesign: Search Dialog, Library, Projects, Archived Chats & Account Menu ===
function escapeRegex(str) {
  return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function highlightText(container, text, query) {
  const s = String(text || "");
  const q = String(query || "").trim();
  if (!q) {
    container.textContent = s;
    return;
  }
  const re = new RegExp(`(${escapeRegex(q)})`, "ig");
  const parts = s.split(re);
  parts.forEach((p, idx) => {
    if (idx % 2 === 1) {
      const m = document.createElement("mark");
      m.textContent = p;
      container.append(m);
    } else {
      container.append(document.createTextNode(p));
    }
  });
}

let searchDebounceTimer = null;
let searchRevision = 0;

function invalidateSearch() {
  clearTimeout(searchDebounceTimer);
  searchRevision++;
  $("search-results")?.replaceChildren();
  $("search-modal-input")?.removeAttribute("aria-activedescendant");
}

function selectSearchRow(rows, index) {
  searchSelectedIndex = index;
  rows.forEach((row, i) => {
    row.classList.toggle("is-selected", i === index);
    row.setAttribute("aria-selected", String(i === index));
  });
  $("search-modal-input").setAttribute("aria-activedescendant", rows[index].id);
  rows[index].scrollIntoView({ block: "nearest" });
}
let searchSelectedIndex = 0;
let searchLastResults = [];

async function runSearchModalQuery() {
  const inp = $("search-modal-input");
  const projSel = $("search-project-filter");
  const box = $("search-results");
  if (!inp || !box) return;
  const q = inp.value.trim();
  invalidateSearch();
  const revision = searchRevision;
  const pid = projSel?.value || "";
  const url = `/api/chats/search?q=${encodeURIComponent(q)}&limit=30` + (pid ? `&project_id=${encodeURIComponent(pid)}` : "");
  try {
    const items = await api(url);
    if (revision !== searchRevision) return;
    searchLastResults = Array.isArray(items) ? items : [];
    searchSelectedIndex = 0;
    box.replaceChildren();
    if (!searchLastResults.length) {
      const empty = document.createElement("p");
      empty.className = "empty-history";
      empty.textContent = q ? "No matching conversations or messages." : "No recent conversations.";
      box.append(empty);
      return;
    }
    searchLastResults.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.id = "chat-match-" + idx;
      btn.className = "search-result-item" + (idx === 0 ? " is-selected" : "");
      btn.setAttribute("role", "option");
      const top = document.createElement("div");
      top.className = "search-result-top";
      const titleEl = document.createElement("span");
      highlightText(titleEl, displayChatTitle(item.title) || "New chat", q);
      const dateEl = document.createElement("span");
      dateEl.className = "search-result-date";
      dateEl.textContent = item.updated_at ? new Date(item.updated_at).toLocaleDateString() : "";
      top.append(titleEl, dateEl);
      btn.append(top);
      if (item.snippet) {
        const snip = document.createElement("div");
        snip.className = "search-result-snippet";
        highlightText(snip, item.snippet, q);
        btn.append(snip);
      }
      btn.addEventListener("click", () => {
        $("search-dialog")?.close();
        selectChat(item.id);
        if (matchMedia("(max-width: 900px)").matches) setSidebar(false);
      });
      box.append(btn);
    });
    selectSearchRow([...box.children], 0);
  } catch {
    if (revision === searchRevision) box.textContent = "Search unavailable.";
  }
}

let searchOpening = 0;
async function openSearchDialog() {
  const dlg = $("search-dialog");
  if (!dlg) return;
  const inp = $("search-modal-input");
  if (dlg.open) {
    inp?.focus();
    return;
  }
  if (document.querySelector("dialog[open]")) return;
  const opening = ++searchOpening;
  closeFloatingMenus();
  const projSel = $("search-project-filter");
  projSel?.replaceChildren(new Option("All projects", ""));
  dlg.showModal();
  if (inp) {
    inp.value = "";
    inp.focus();
  }
  runSearchModalQuery();
  if (projSel) {
    const projs = await api("/api/projects").catch(() => []);
    if (opening !== searchOpening || !dlg.open) return;
    for (const p of projs || []) projSel.append(new Option(p.name, p.id));
  }
}

$("search-modal-input")?.addEventListener("input", () => {
  invalidateSearch();
  searchDebounceTimer = setTimeout(runSearchModalQuery, 140);
});
$("search-project-filter")?.addEventListener("change", runSearchModalQuery);
$("search-dialog")?.addEventListener("close", invalidateSearch);
$("search-dialog")?.addEventListener("click", e => {
  if (e.target === $("search-dialog")) $("search-dialog").close();
});
$("search-dialog")?.addEventListener("keydown", e => {
  if (e.key === "Escape") {
    e.preventDefault();
    $("search-dialog").close();
    return;
  }
  const box = $("search-results");
  const rows = box ? [...box.querySelectorAll(".search-result-item")] : [];
  if (!rows.length) return;
  if (document.activeElement !== $("search-modal-input")) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const step = e.key === "ArrowDown" ? 1 : -1;
    selectSearchRow(rows, (searchSelectedIndex + step + rows.length) % rows.length);
  } else if (e.key === "Enter") {
    e.preventDefault();
    rows[searchSelectedIndex]?.click();
  }
});

// Library Dialog
let libraryGridView = true;
async function loadLibraryItems() {
  const box = $("library-items");
  if (!box) return;
  const q = $("library-search")?.value.trim() || "";
  const kind = $("library-kind")?.value || "all";
  box.className = "library-items " + (libraryGridView ? "is-grid" : "is-list");
  try {
    const items = await api(`/api/library?q=${encodeURIComponent(q)}&kind=${encodeURIComponent(kind)}`);
    box.replaceChildren();
    if (!items.length) {
      box.textContent = "No uploaded documents or generated images yet.";
      return;
    }
    items.forEach(item => {
      const card = document.createElement("div");
      card.className = "library-card";
      if (item.kind === "image" && item.url) {
        const img = document.createElement("img");
        img.className = "library-thumb";
        img.src = item.url;
        img.alt = item.name;
        card.append(makeActionBtn("Preview","Open full-size image",()=>openImageViewer(img.src,img.alt)),img);
      }
      const title = document.createElement("strong");
      title.style.fontSize = "13px";
      title.textContent = item.name;
      const meta = document.createElement("small");
      meta.style.color = "var(--muted)";
      meta.textContent = `${item.kind === "image" ? "Image" : "Document"} · ${Math.max(1, Math.round((item.size_bytes || 0) / 1024))} KB`;
      const acts = document.createElement("div");
      acts.className = "library-card-actions";
      if (item.url) {
        const dl = document.createElement("a");
        dl.href = item.url;
        dl.download = item.name;
        dl.className = "action-btn";
        dl.textContent = "Download";
        acts.append(dl);
      }
      if (item.chat_id) {
        const openBtn = makeActionBtn("Open chat", "Open associated conversation", () => {
          $("library-dialog")?.close();
          selectChat(item.chat_id);
        });
        acts.append(openBtn);
      }
      const delBtn = makeActionBtn("Delete", "Delete item", async () => {
        if (!(await showConfirmDialog({ title: "Delete from Library?", message: `Delete "${item.name}" from Library?`, confirmLabel: "Delete", danger: true }))) return;
        await fetch(`/api/library/${encodeURIComponent(item.kind)}/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        loadLibraryItems();
      });
      acts.append(delBtn);
      card.append(title, meta, acts);
      box.append(card);
    });
  } catch {
    box.textContent = "Unable to load Library.";
  }
}

$("side-library-btn")?.addEventListener("click", () => {
  if (matchMedia("(max-width: 900px)").matches) setSidebar(false);
  try { if (window.location.pathname !== "/library") window.history.pushState({ view: "library" }, "", "/library"); } catch {}
  $("library-dialog")?.showModal();
  loadLibraryItems();
});
$("library-dialog")?.addEventListener("close", () => {
  if (window.location.pathname === "/library") {
    const targetUrl = state.selected ? `/c/${encodeURIComponent(state.selected)}` : "/";
    window.history.replaceState({}, "", targetUrl);
  }
});
$("library-search")?.addEventListener("input", loadLibraryItems);
$("library-kind")?.addEventListener("change", loadLibraryItems);
$("library-view-toggle")?.addEventListener("click", () => {
  libraryGridView = !libraryGridView;
  $("library-view-toggle").textContent = libraryGridView ? "Grid" : "List";
  loadLibraryItems();
});

// Projects Drawer & Dialog
let editingProjectId = null;
async function loadProjectsSidebar() {
  const list = $("projects-list");
  if (!list) return;
  try {
    const projs = await api("/api/projects");
    list.replaceChildren();
    (projs || []).forEach(p => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "side-sub-item" + (state.activeProjectId === p.id ? " active" : "");
      const dot = document.createElement("span");
      dot.className = "proj-dot";
      dot.style.background = p.color || "#A8D5BA";
      const lbl = document.createElement("span");
      lbl.className = "side-nav-label";
      lbl.textContent = p.name;
      btn.append(dot, lbl);
      btn.addEventListener("click", () => {
        state.activeProjectId = state.activeProjectId === p.id ? null : p.id;
        loadProjectsSidebar();
        refresh();
      });
      btn.addEventListener("contextmenu", e => {
        e.preventDefault();
        openProjectDialog(p);
      });
      list.append(btn);
    });
  } catch {}
}

function openProjectDialog(proj = null) {
  editingProjectId = proj?.id || null;
  $("project-dialog-title").textContent = proj ? "Edit Project" : "New Project";
  $("proj-name-input").value = proj?.name || "";
  $("proj-color-input").value = proj?.color || "#A8D5BA";
  $("proj-instructions-input").value = proj?.instructions || "";
  $("proj-delete-btn").hidden = !proj;
  $("project-dialog")?.showModal();
  $("proj-name-input")?.focus();
}

$("side-projects-toggle")?.addEventListener("click", () => {
  const drawer = $("projects-drawer");
  const toggle = $("side-projects-toggle");
  if (!drawer || !toggle) return;
  const open = drawer.hidden;
  drawer.hidden = !open;
  toggle.setAttribute("aria-expanded", String(open));
  if (open) loadProjectsSidebar();
});
$("new-project-btn")?.addEventListener("click", () => openProjectDialog(null));
$("proj-save-btn")?.addEventListener("click", async () => {
  const name = $("proj-name-input")?.value.trim();
  if (!name) return;
  const body = {
    name,
    color: $("proj-color-input")?.value || "#A8D5BA",
    instructions: $("proj-instructions-input")?.value || "",
  };
  if (editingProjectId) {
    await api(`/api/projects/${editingProjectId}`, json("PATCH", body));
  } else {
    await api("/api/projects", json("POST", body));
  }
  $("project-dialog")?.close();
  loadProjectsSidebar();
});
$("proj-delete-btn")?.addEventListener("click", async () => {
  if (!editingProjectId || !(await showConfirmDialog({ title: "Delete project?", message: "Delete this project?", confirmLabel: "Delete", danger: true }))) return;
  await fetch(`/api/projects/${editingProjectId}`, { method: "DELETE" });
  $("project-dialog")?.close();
  loadProjectsSidebar();
});

// Archived Chats Dialog
async function openArchivedDialog() {
  const dlg = $("archived-dialog");
  const box = $("archived-list");
  if (!dlg || !box) return;
  dlg.showModal();
  try {
    const archived = await archivedChats();
    box.replaceChildren();
    if (!archived.length) {
      box.textContent = "No archived conversations.";
      return;
    }
    archived.forEach(c => {
      const row = document.createElement("div");
      row.className = "memory-row";
      const txt = document.createElement("span");
      txt.textContent = displayChatTitle(c.title) || "Conversation";
      const restoreBtn = makeActionBtn("Restore", "Restore conversation", async () => {
        await api(`/api/chats/${c.id}`, json("PATCH", { archived: false }));
        openArchivedDialog();
        refresh();
      });
      const delBtn = makeActionBtn("Delete", "Delete permanently", async () => {
        await fetch(`/api/chats/${c.id}`, { method: "DELETE" });
        openArchivedDialog();
        refresh();
      });
      row.append(txt, restoreBtn, delBtn);
      box.append(row);
    });
  } catch {
    box.textContent = "Unable to load archived chats.";
  }
}

// Account Menu
function syncAccountMenuMeta() {
  const name = ($("profile")?.textContent || "Personal").trim();
  const initial = ($("avatar")?.textContent || name.charAt(0) || "T").trim();
  if ($("acct-menu-name")) $("acct-menu-name").textContent = name;
  if ($("acct-menu-avatar")) $("acct-menu-avatar").textContent = initial;
  if ($("acct-menu-sub")) $("acct-menu-sub").textContent = "Local workspace";
}

function setAccountMenuOpen(open, restoreFocus = false) {
  const menu = $("account-menu");
  const btn = $("account-menu-btn");
  if (!menu || !btn) return;
  if (open) syncAccountMenuMeta();
  menu.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
  if (!open && restoreFocus) btn.focus();
}

$("account-menu-btn")?.addEventListener("click", e => {
  e.stopPropagation();
  const menu = $("account-menu");
  if (!menu) return;
  closeFloatingMenus();
  setAccountMenuOpen(menu.hidden);
});

document.addEventListener("click", e => {
  const menu = $("account-menu");
  const btn = $("account-menu-btn");
  if (menu && !menu.hidden && !menu.contains(e.target) && !btn?.contains(e.target)) {
    setAccountMenuOpen(false);
  }
});

document.addEventListener("keydown", e => {
  const menu = $("account-menu");
  if (e.key === "Escape" && menu && !menu.hidden) {
    setAccountMenuOpen(false, true);
  }
});

$("acct-header")?.addEventListener("click", () => { setAccountMenuOpen(false); openSettingsDialog("general"); });
$("acct-workspace")?.addEventListener("click", () => { setAccountMenuOpen(false); openWorkspaceModal(); });
$("acct-personalization")?.addEventListener("click", () => { setAccountMenuOpen(false); openSettingsDialog("personalization"); });
$("acct-profile")?.addEventListener("click", () => { setAccountMenuOpen(false); openSettingsDialog("general"); });
$("acct-settings")?.addEventListener("click", () => { setAccountMenuOpen(false); openSettingsDialog("general"); });
$("acct-help")?.addEventListener("click", () => { setAccountMenuOpen(false); openSettingsDialog("about"); });

// === Developer Mode Toggle & Add to Project Sources ===
function syncDeveloperMode() {
  let enabled = false;
  try { enabled = localStorage.getItem("ai-app-dev-mode") === "true"; } catch {}
  if ($("pref-dev-mode")) $("pref-dev-mode").checked = enabled;
  if ($("stab-developer")) $("stab-developer").hidden = !enabled;
  document.querySelectorAll(".dev-only").forEach(el => { el.hidden = !enabled; });
}
syncDeveloperMode();

$("pref-dev-mode")?.addEventListener("change", () => {
  const enabled = Boolean($("pref-dev-mode")?.checked);
  try { localStorage.setItem("ai-app-dev-mode", String(enabled)); } catch {}
  if ($("stab-developer")) $("stab-developer").hidden = !enabled;
  document.querySelectorAll(".dev-only").forEach(el => { el.hidden = !enabled; });
  api("/api/settings/developer", json("POST", { enabled })).catch(() => {});
});

function syncFontSize() {
  let size = "normal";
  try { size = localStorage.getItem("ai-app-font-size") || "normal"; } catch {}
  document.documentElement.dataset.fontSize = size;
  if ($("pref-font-size")) $("pref-font-size").value = size;
}
syncFontSize();
$("pref-font-size")?.addEventListener("change", () => {
  const size = $("pref-font-size")?.value || "normal";
  document.documentElement.dataset.fontSize = size;
  try { localStorage.setItem("ai-app-font-size", size); } catch {}
});

let pendingShareText = "";
function openShareDialog(text) {
  pendingShareText = String(text || "");
  const dlg = $("share-dialog");
  const prev = $("share-preview-text");
  const nativeBtn = $("share-native-btn");
  if (!dlg || !prev) return;
  prev.value = pendingShareText;
  if (nativeBtn) nativeBtn.hidden = typeof navigator.share !== "function";
  dlg.showModal();
}
$("share-copy-btn")?.addEventListener("click", async () => {
  if (!await copyText(pendingShareText)) return;
  $("share-dialog")?.close();
  status("Response copied for sharing.");
});
$("share-export-btn")?.addEventListener("click", () => {
  const blob = new Blob([pendingShareText], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "thinkframe-response.md";
  a.click();
  URL.revokeObjectURL(a.href);
  $("share-dialog")?.close();
});
$("share-native-btn")?.addEventListener("click", async () => {
  if (navigator.share) {
    try { await navigator.share({ title: "ThinkFrame AI Response", text: pendingShareText }); } catch {}
  }
  $("share-dialog")?.close();
});

document.querySelector('.stab[data-stab="developer"]')?.addEventListener("click", () => {
  loadModelsSettingsUI();
  loadSettingsDiagnostics();
  loadDeveloperConnectorConfigs();
});

async function loadDeveloperConnectorConfigs() {
  const box = $("dev-connector-configs");
  if (!box) return;
  try {
    const data = await api("/api/connectors/configs");
    const list = data.configs || [];
    box.replaceChildren();
    list.forEach(cfg => {
      const row = document.createElement("div");
      row.className = "dev-conn-row";
      row.style.cssText = "padding:8px 0;border-bottom:1px solid var(--border);display:flex;flex-direction:column;gap:6px;";
      const head = document.createElement("div");
      head.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;";
      const nameEl = document.createElement("strong");
      nameEl.textContent = cfg.provider || "";
      const stateEl = document.createElement("span");
      stateEl.style.cssText = "font-size:12px;color:var(--muted);";
      stateEl.textContent = `${cfg.configured ? "Configured (" + (cfg.client_id_preview || "") + ")" : "Not configured"} · ${cfg.auth_type || ""}`;
      head.append(nameEl, stateEl);
      const meta = document.createElement("div");
      meta.style.cssText = "font-size:11px;color:var(--muted);word-break:break-all;";
      const cbCode = document.createElement("code");
      cbCode.textContent = cfg.callback_url || "";
      const envCode = document.createElement("code");
      envCode.textContent = cfg.client_id_env || "";
      const regLink = document.createElement("a");
      const rawUrl = String(cfg.registration_url || "");
      regLink.href = /^https?:\/\//i.test(rawUrl) ? rawUrl : "#";
      regLink.target = "_blank";
      regLink.rel = "noopener noreferrer";
      regLink.textContent = "Register app";
      meta.append("Callback: ", cbCode, " · Env: ", envCode, " · ", regLink);
      const controls = document.createElement("div");
      controls.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
      const inp = document.createElement("input");
      inp.type = "text";
      inp.placeholder = "OAuth Client ID";
      inp.style.cssText = "flex:1;min-width:140px;";
      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "action-btn";
      saveBtn.textContent = "Save";
      saveBtn.onclick = async () => {
        await api(`/api/connectors/${encodeURIComponent(cfg.provider)}/config`, json("POST", { client_id: inp.value.trim(), callback_url: cfg.callback_url }));
        loadDeveloperConnectorConfigs();
        loadIntegrationsUI?.();
        status(`Saved ${cfg.provider} configuration.`);
      };
      const testBtn = document.createElement("button");
      testBtn.type = "button";
      testBtn.className = "action-btn";
      testBtn.textContent = "Test";
      testBtn.onclick = async () => {
        const res = await api(`/api/connectors/${encodeURIComponent(cfg.provider)}/test`, json("POST", {}));
        status(`${cfg.provider}: ${res.config?.configured ? "Client ID configured" : "Registration required"} · ${res.health?.connected ? "Connected" : "Not connected"}`);
      };
      controls.append(inp, saveBtn, testBtn);
      row.append(head, meta, controls);
      box.append(row);
    });
  } catch (err) {
    box.replaceChildren();
    const msg = document.createElement("span");
    msg.textContent = `Unable to load connector configurations (${err?.message || "network error"}). `;
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "action-btn";
    retryBtn.textContent = "Retry";
    retryBtn.onclick = () => loadDeveloperConnectorConfigs();
    box.append(msg, retryBtn);
  }
}

let pendingSourceCtx = null;
async function openProjectSourceDialog({ content, messageId, versionId }) {
  const dlg = $("project-source-dialog");
  const sel = $("ps-project-select");
  const titleInp = $("ps-title-input");
  const newProjInp = $("ps-new-project");
  const prevBox = $("ps-content-preview") || $("ps-preview-text");
  if (!dlg || !sel) return;
  pendingSourceCtx = { content, messageId, versionId };
  const projs = await api("/api/projects").catch(() => []);
  sel.replaceChildren();
  if (!projs.length) {
    sel.append(new Option("+ Create default project", "__new__"));
  } else {
    projs.forEach(p => sel.append(new Option(p.name, p.id)));
    sel.append(new Option("+ Create new project", "__new__"));
  }
  if (newProjInp) newProjInp.value = "";
  const firstLine = String(content || "").trim().split("\n")[0];
  if (titleInp) titleInp.value = firstLine.replace(/^[#*\s]+/, "").slice(0, 80) || "Saved response";
  if (prevBox) prevBox.value = String(content || "");
  dlg.showModal();
  titleInp?.focus();
}

$("ps-cancel-btn")?.addEventListener("click", () => $("project-source-dialog")?.close());

$("ps-save-btn")?.addEventListener("click", async () => {
  if (!pendingSourceCtx) return;
  let pid = $("ps-project-select")?.value;
  const newName = $("ps-new-project")?.value.trim();
  if (newName || !pid || pid === "__new__") {
    const created = await api("/api/projects", json("POST", { name: newName || "My Project" })).catch(() => null);
    pid = created?.id;
  }
  if (!pid) { status("Unable to select project.", true); return; }
  const title = $("ps-title-input")?.value.trim() || "Saved response";
  await api(`/api/projects/${pid}/sources`, json("POST", {
    title,
    content: pendingSourceCtx.content,
    source_chat_id: state.selected || null,
    source_message_id: pendingSourceCtx.messageId ?? null,
    version_id: pendingSourceCtx.versionId || "",
  }));
  $("project-source-dialog")?.close();
  loadProjectsSidebar?.();
  status("Added to project sources.");
});

document.addEventListener("click", e => {
  if (activeRespMenu && !activeRespMenu.menu.contains(e.target) && !activeRespMenu.anchor?.contains(e.target)) {
    closeRespMenus();
  }
});

document.addEventListener("keydown", e => {
  if (e.key === "Escape" && activeRespMenu) {
    const anc = activeRespMenu.anchor;
    closeRespMenus();
    anc?.focus();
  }
});

// === Local Voice Input (Microphone -> Live Waveform -> Local Whisper STT) ===
let voiceRecorder = null;
let voiceStream = null;
let voiceChunks = [];
let voiceTimerId = null;
let voiceRafId = 0;
let voiceAudioCtx = null;
let voiceCancelled = false;
let transcription = null;
$("voice-pause-btn")?.addEventListener("click", () => {
  if (!voiceRecorder || voiceRecorder.state === "inactive") return;
  if (voiceRecorder.state === "paused") voiceRecorder.resume();
  else voiceRecorder.pause();
  const paused = voiceRecorder.state === "paused";
  $("voice-pause-btn").textContent = paused ? "Resume" : "Pause";
  $("voice-status").textContent = paused ? "Paused" : "Listening…";
});

function stopVoiceUi() {
  clearInterval(voiceTimerId);
  cancelAnimationFrame(voiceRafId);
  voiceStream?.getTracks().forEach(t => t.stop());
  voiceAudioCtx?.close().catch(() => {});
  voiceStream = null;
  voiceAudioCtx = null;
  voiceRecorder = null;
  if ($("voice-bar")) $("voice-bar").hidden = true;
  $("mic-btn")?.classList.remove("is-recording");
}

async function startVoiceRecording(voiceChat = false) {
  if (state.voicePending || state.voiceRequesting) return;
  stopPlayback();
  const originalChat = state.selected;
  const originalLoad = state.loadId;
  if (voiceRecorder && voiceRecorder.state !== "inactive") {
    voiceCancelled = false;
    voiceRecorder.stop();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
    status("Voice recording is not supported in this browser.", true);
    return;
  }
  try {
    state.voiceRequesting = true;
    voiceStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (state.loadId !== originalLoad || state.selected !== originalChat) { stopVoiceUi(); return; }
  } catch (err) {
    const msg = err?.name === "NotAllowedError" ? "Microphone permission denied." : "No microphone found or permission denied.";
    status(msg, true);
    return;
  } finally {
    state.voiceRequesting = false;
  }

  voiceCancelled = false;
  voiceChunks = [];
  if ($("voice-bar")) $("voice-bar").hidden = false;
  if ($("voice-status")) $("voice-status").textContent = "Listening…";
  if ($("voice-timer")) $("voice-timer").textContent = "0:00";
  $("voice-stop-btn").textContent = voiceChat ? "Stop and send" : "Stop";
  $("mic-btn")?.classList.add("is-recording");

  $("voice-pause-btn").hidden = $("voice-stop-btn").hidden = false;
  $("voice-pause-btn").textContent = "Pause";
  let elapsedMs = 0, lastTick = Date.now();
  voiceTimerId = setInterval(() => {
    const now = Date.now();
    if (voiceRecorder?.state === "recording") elapsedMs += now - lastTick;
    lastTick = now;
    if (elapsedMs >= 300000 && voiceRecorder?.state === "recording") {
      voiceChat = false; // A duration limit must never send a message automatically.
      voiceRecorder.stop();
      return;
    }
    const sec = Math.floor(elapsedMs / 1000);
    const m = Math.floor(sec / 60);
    const s = String(sec % 60).padStart(2, "0");
    if ($("voice-timer")) $("voice-timer").textContent = `${m}:${s}`;
  }, 500);

  // Live waveform
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (Ctx && $("voice-wave")) {
      voiceAudioCtx = new Ctx();
      const src = voiceAudioCtx.createMediaStreamSource(voiceStream);
      const analyser = voiceAudioCtx.createAnalyser();
      analyser.fftSize = 64;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.frequencyBinCount);
      const canvas = $("voice-wave");
      const ctx2d = canvas.getContext("2d");
      const draw = () => {
        analyser.getByteFrequencyData(buf);
        ctx2d.clearRect(0, 0, canvas.width, canvas.height);
        ctx2d.fillStyle = "#0A84FF";
        const barW = Math.max(2, Math.floor(canvas.width / buf.length) - 1);
        for (let i = 0; i < buf.length; i++) {
          const h = Math.max(2, (buf[i] / 255) * canvas.height);
          ctx2d.fillRect(i * (barW + 1), (canvas.height - h) / 2, barW, h);
        }
        voiceRafId = requestAnimationFrame(draw);
      };
      draw();
    }
  } catch {}

  try { voiceRecorder = new MediaRecorder(voiceStream); }
  catch { stopVoiceUi(); status("This browser cannot record microphone audio.", true); return; }
  voiceRecorder.onerror = () => {
    voiceCancelled = true;
    stopVoiceUi();
    status("Recording was interrupted. Check your microphone.", true);
  };
  voiceRecorder.ondataavailable = e => { if (e.data && e.data.size > 0) voiceChunks.push(e.data); };
  voiceRecorder.onstop = async () => {
    const wasCancelled = voiceCancelled || state.loadId !== originalLoad || state.selected !== originalChat;
    const blob = new Blob(voiceChunks, { type: voiceRecorder?.mimeType || "audio/webm" });
    stopVoiceUi();
    voiceChunks = [];
    if (wasCancelled || blob.size < 256) {
      if (!wasCancelled) status("Empty recording discarded.");
      return;
    }
    state.voicePending = true;
    transcription = new AbortController();
    $("voice-bar").hidden = false;
    $("voice-pause-btn").hidden = $("voice-stop-btn").hidden = true;
    $("voice-status").textContent = "Transcribing…";
    updateControls();
    status("Transcribing speech locally…");
    try {
      const fd = new FormData();
      fd.append("file", blob, "recording.webm");
      const lang = $("pref-language")?.value || "auto";
      const res = await api(`/api/voice/transcribe?language=${encodeURIComponent(lang)}`, {method:"POST", body:fd, signal:transcription.signal});
      if (voiceCancelled) return;
      $("voice-bar").hidden = true;
      if (res.ok && res.text) {
        if (state.selected !== originalChat || state.loadId !== originalLoad) return;
        if (voiceChat && !input.value.trim() && !attachment && !state.attachedResources.length && !state.busy && state.online && !state.modelLoading && state.chatModels.length) {
          const before = messages.querySelectorAll(".message.assistant").length;
          await runGeneration(res.text.trim(), false);
          if (!state.lastOutcome && !state.busy && originalLoad === state.loadId && messages.querySelectorAll(".message.assistant").length > before) {
            if (!voiceCancelled && !messages.querySelector(".message.assistant:last-of-type .msg-incomplete-note")) {
              [...messages.querySelectorAll(".message.assistant")].pop()?._readAloud?.();
            }
          }
          return;
        }
        const prefix = input.value && !/\s$/.test(input.value) ? " " : "";
        input.value = (input.value + prefix + res.text).trimStart();
        resizeInput();
        updateControls();
        input.focus({ preventScroll: true });
        status("Transcription inserted.");
      } else {
        status(res.error || "No speech detected.", !res.ok);
      }
    } catch (e) {
      if (e?.name !== "AbortError") status("Local transcription failed: " + (e?.message || "unknown error"), true);
    } finally {
      transcription = null;
      $("voice-bar").hidden = true;
      state.voicePending = false;
      updateControls();
    }
  };
  try { voiceRecorder.start(); }
  catch { stopVoiceUi(); status("Recording could not start.", true); }
}

function cancelAudioSession() {
  stopPlayback();
  voiceCancelled = true;
  transcription?.abort();
  if (voiceRecorder) {
    voiceRecorder.onstop = voiceRecorder.ondataavailable = voiceRecorder.onerror = null;
    if (voiceRecorder.state !== "inactive") voiceRecorder.stop();
  }
  voiceChunks = [];
  stopVoiceUi();
}
window.addEventListener("pagehide", cancelAudioSession);

$("mic-btn")?.addEventListener("click", () => startVoiceRecording(false));
$("voice-entry")?.addEventListener("click", () => startVoiceRecording(true));
if (navigator.mediaDevices?.getUserMedia && window.MediaRecorder) {
  api("/api/voice/status").then(info => {
    state.voiceAvailable = Boolean(info.stt_available && (info.tts_available || window.speechSynthesis?.getVoices().some(v => v.localService)));
    updateControls();
  }).catch(() => {});
}
$("voice-stop-btn")?.addEventListener("click", () => {
  if (voiceRecorder && voiceRecorder.state !== "inactive") {
    voiceCancelled = false;
    voiceRecorder.stop();
  }
});
$("voice-cancel-btn")?.addEventListener("click", () => {
  voiceCancelled = true;
  transcription?.abort();
  if (voiceRecorder && voiceRecorder.state !== "inactive") voiceRecorder.stop();
  else stopVoiceUi();
});

window.ThinkFrameExportOptions = () => ({
  library: Boolean(state.selected && !state.temporaryChat && state.contract === 2),
  slides: state.presentationExport === true
});
window.ThinkFrameExport = async ({title, content, format, save}) => {
  if (save && !window.ThinkFrameExportOptions().library) throw Error("Open a saved chat first.");
  const data = {title, content, format};
  if (save) data.library_chat = state.selected;
  const response = await (window.workspaceFetch || fetch)("/api/artifacts/export", json("POST", data));
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(error.detail || "Export unavailable. Check the local server version.");
  }
  if (save) {
    const record = await response.json();
    if (!record.id || !record.size_bytes) throw Error("Library save was not confirmed.");
    status("Saved " + record.filename + " to Library.");
    return;
  }
  const filename = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1];
  if (!filename?.endsWith("." + format)) throw Error("Unexpected export response.");
  const blob = await response.blob();
  if (!blob.size) throw Error("The file is empty.");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
};

window.ThinkFrameArtifactSave = async function ({ card, content, title, originalContent }) {
  const msgEl = card?.closest?.(".message.assistant");
  const messageId = msgEl?.dataset?.messageId;
  if (!state.selected || !messageId) {
    status("Save is unavailable for temporary or unfinished messages. Copy or download your draft.", true);
    return false;
  }
  const blockIndex = [...msgEl.querySelectorAll(".tf-writing-artifact")].indexOf(card);
  try {
    const res = await api(`/api/chats/${encodeURIComponent(state.selected)}/messages/${encodeURIComponent(messageId)}/artifact`, json("PATCH", {
      content,
      title,
      original_content: originalContent || null,
      block_index: blockIndex,
    }));
    if (!res?.ok || typeof res.content !== "string") throw new Error("Save was not confirmed.");
    msgEl._responseSource = res.content;
    status(`Artifact saved (v${res.version_count || 1}).`);
    return true;
  } catch (e) {
    status(`Could not save artifact edit: ${e?.message || "error"}`, true);
  }
};

function applyRouteFromLocation() {
  const p = String(window.location.pathname || "/");
  const sm = p.match(/^\/settings(?:\/([^/]+))?\/?$/);
  if (sm) {
    closePluginsPage({ skipPush: true });
    const mappedTab = sm[1] === "plugins" ? "integrations" : (sm[1] || "general");
    openSettingsDialog(mappedTab, { skipPush: true });
    return;
  }
  closeSettingsPage({ skipPush: true });
  if (p === "/plugins" || p === "/apps") {
    openPluginsPage({ skipPush: true });
    return;
  }
  closePluginsPage({ skipPush: true });
  const cid = getChatIdFromUrl();
  if (cid) {
    if (cid !== state.selected) selectChat(cid, { replaceUrl: true, skipPush: true, allowWhileBusy: true });
    return;
  }
  if (p === "/library") {
    $("library-dialog")?.showModal?.();
    loadLibraryItems?.();
    return;
  }
  if (p === "/workspace") {
    openWorkspaceModal?.();
    return;
  }
  const pm = p.match(/^\/projects\/([^/]+)\/?$/);
  if (pm) {
    const drawer = $("projects-drawer");
    if (drawer) drawer.hidden = false;
    $("side-projects-toggle")?.setAttribute("aria-expanded", "true");
    return;
  }
  if (state.selected || ["loading","offline"].includes(document.documentElement.dataset.chatBoot)) {
    newChat(true, { skipPush: true });
  }
}

window.addEventListener("popstate", applyRouteFromLocation);

// Restore active route (conversation, apps, library, workspace, or project) on initial load / refresh
applyRouteFromLocation();

// Start backend generation state sync for frontend-backend synchronization
startBackendStateSync();
