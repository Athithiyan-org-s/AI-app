// This bridge is present only in the local Windows shell.
(() => {
  const host = window.chrome?.webview;
  if (!host || location.origin !== "http://127.0.0.1:8000") return;
  // WebView2 browser accelerators are disabled by the native shell.
  window.addEventListener("keydown",event=>{
    if (event.ctrlKey && !event.altKey && event.key.toLowerCase()==="r") {
      event.preventDefault();
      if (!event.repeat && !attachmentReading) {
        rememberChatView();
        location.reload();
      }
    }
  });
  const send = key => host.postMessage("desktop:" + key);
  window.tfaCanReload = () => {
    const clear = () => !state.busy && !state.controller && !attachment && !attachmentReading && !recovery && !activeInlineEditor && !(state.temporaryChat && document.querySelector("article.message")) &&
      !state.attachedResources?.length && !document.getElementById("message")?.value &&
      !document.querySelector('dialog[open], [contenteditable="true"]:focus, textarea:focus:not(#message)');
    return clear();
  };
  const nav = document.createElement("button");
  nav.type = "button";
  nav.className = "settings-nav-item stab";
  nav.dataset.stab = "desktop";
  nav.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="2" y="3" width="20" height="14" rx="2"/><path d="M12 17v4M7 21h10"/></svg> Desktop';
  nav.onclick = () => { _activateSettingsTab("desktop"); send("get"); };
  document.querySelector('[data-stab="appearance"]').after(nav);
  const panel = document.createElement("section");
  panel.className = "stab-panel";
  panel.dataset.panel = "desktop";
  panel.hidden = true;
  panel.innerHTML = '<h1 class="settings-page-title">Desktop</h1><p class="settings-page-desc">ThinkFrame AI · TFA 1.1</p>';
  document.querySelector('[data-panel="appearance"]').after(panel);
  function row(label, control, info = "") {
    const wrap = document.createElement("label");
    wrap.className = "settings-row";
    wrap.innerHTML = '<span class="settings-row-info"><span class="settings-row-title"></span><div class="settings-row-desc"></div></span>';
    wrap.querySelector(".settings-row-title").textContent = label;
    wrap.querySelector(".settings-row-desc").textContent = info;
    control.setAttribute("aria-label",label);
    wrap.append(control);
    panel.append(wrap);
    return control;
  }
  const fields = {};
  for (const [key,title,info] of [
    ["startup","Start with Windows"],
    ["open","Open application on startup","Show the window when you sign in."],
    ["minimize","Minimize to system tray","Off keeps ThinkFrame on the taskbar. Turn on to hide it in the system tray."],
    ["keep","Keep running in background","Closing the window leaves ThinkFrame in the tray."]
  ]) {
    const input = row(title,document.createElement("input"),info);
    input.type = "checkbox";
    input.onchange = () => send(key);
    fields[key] = input;
  }
  const idle = row("Idle model unloading",document.createElement("select"),"Release model memory after inactivity. The next request loads it again.");
  idle.className = "settings-select";
  for (const minutes of [0,5,15,30,60]) idle.add(new Option(minutes ? minutes+" min" : "Never",minutes));
  idle.onchange = () => send("idle:"+idle.value);


  const note = document.createElement("p");
  note.setAttribute("role","status");
  for(const [key,title,action] of [["status","Application status","Check status"],["restart","Restart application","Restart"]]){
    const button = row(title,document.createElement("button"));
    button.type="button"; button.className="btn"; button.textContent=action;
    button.onclick=()=>{
      note.textContent=key==="restart"?"Restart requested. Finish active work and send or clear your draft.":"Checking…";
      send(key);
    };
  }
  panel.append(note);
  host.addEventListener("message",({data})=>{
    if(data.kind==="health")note.textContent=data.ok?"ThinkFrame is ready.":"Local service unavailable.";
    if(data.kind==="desktop"){
      for(const [key,input] of Object.entries(fields))input.checked=data.prefs[key];
      fields.open.disabled=!fields.startup.checked;
      idle.value=data.prefs.idle;
      idle.disabled=!data.managed;
      if(!data.managed)note.textContent="A separately started server controls model memory and backend restarts.";
      if(data.show)openSettingsDialog("desktop");
      else if(location.pathname==="/settings/desktop")_activateSettingsTab("desktop",{skipPush:true});
    }
  });
  send("get");
})();
