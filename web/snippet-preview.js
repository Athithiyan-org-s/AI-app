// Only the trusted controller runs in this opaque-origin iframe. User JS runs
// in a disposable worker, with no access to the window or desktop bridge.
(() => {
  function controller() {
    const output = document.querySelector("main"), log = document.querySelector("pre");
    let worker, timer, url, total = 0;
    function stop(note) {
      clearTimeout(timer);
      if (worker) worker.terminate();
      if (url) URL.revokeObjectURL(url);
      worker = url = null;
      if (note) log.append("\n"+note);
      parent.postMessage("preview-ended","*");
    }
    function paint(html) {
      const template = document.createElement("template");
      template.innerHTML = html;
      const nodes = template.content.querySelectorAll("*");
      if (nodes.length > 750) throw Error("Too many elements.");
      for (const node of nodes) {
        if (node.namespaceURI !== "http://www.w3.org/1999/xhtml" ||
            !/^(?:div|span|main|section|header|footer|nav|article|aside|button|label|input|p|h[1-6]|ul|ol|li|pre|code|strong|em|b|i|br|hr|style|table|thead|tbody|tr|th|td|a|small|figure|blockquote)$/.test(node.localName)) {
          node.remove();
          continue;
        }
        for (const attr of Array.from(node.attributes))
          if (!/^(id|class|style|title|placeholder|disabled|value)$/.test(attr.name)) node.removeAttribute(attr.name);
      }
      output.replaceChildren(template.content);
    }
    function environment() {
      const transmit = self.postMessage.bind(self);
      let size = 0, count = 0;
      const emit = (type,value) => {
        const text = String(value);
        size += text.length;
        if (++count > 150 || size > 32768) throw Error("Output limit reached");
        transmit([type,text]);
      };
      for (const method of ["log","info","warn","error"])
        console[method] = (...args) => emit("log",args.map(x=>typeof x==="object"?JSON.stringify(x):String(x)).join(" "));
      self.document = {body:{
        set innerHTML(value){ emit("html",value); },
        set textContent(value){ emit("text",value); }
      },write:value=>emit("html",value)};
    }
    addEventListener("message", e => {
      if (e.source !== parent) return;
      if (e.data === "stop") return stop("Stopped.");
      const {lang,source} = e.data;
      try {
        if (lang === "html") { paint(source); stop("Static preview. Scripts and external resources are disabled."); return; }
        if (lang === "css") {
          const sheet = document.createElement("style");
          sheet.textContent = source;
          output.append(sheet);
          const sample = document.createElement("div");
          sample.className = "card";
          sample.innerHTML = "<h1>Heading</h1><p>Sample text</p><button>Button</button>";
          output.append(sample);
          return stop();
        }
        const program = "(" + environment.toString() + ")();\n" + source + "\n;postMessage(['done','']);";
        url = URL.createObjectURL(new Blob([program],{type:"text/javascript"}));
        worker = new Worker(url);
        worker.onerror = event => { event.preventDefault(); stop(String(event.message).slice(0,500)); };
        worker.onmessage = event => {
          if (!worker) return;
          const v = event.data;
          if (!Array.isArray(v) || typeof v[1] !== "string" || (total+=v[1].length+1)>32768) return stop("Output limit reached.");
          try {
            if (v[0]==="html") paint(v[1]);
            if (v[0]==="text") output.textContent = v[1];
            if (v[0]==="log") log.append(v[1]+"\n");
            if (v[0]==="done") stop(total===1?"Finished without output.":"");
          } catch (err) { stop(err.message); }
        };
        timer = setTimeout(()=>stop("Execution stopped after 3 seconds."),3000);
      } catch (err) { stop(err.message); }
    });
  }
  window.openSnippet = (source,lang,run) => {
    const dialog = document.createElement("dialog");
    dialog.className = "snippet-view";
    dialog.setAttribute("aria-label",run?"Isolated preview":"Expanded source");
    const bar = document.createElement("div");
    const close = document.createElement("button");
    close.textContent = "Close";
    close.onclick = ()=>dialog.close();
    bar.append(close);
    dialog.append(bar);
    document.body.append(dialog);
    let timer, listener;
    dialog.addEventListener("close",()=>{
      clearTimeout(timer);
      if (listener) window.removeEventListener("message",listener);
      dialog.remove();
    },{once:true});
    if (!run || source.length>32768) {
      const pre=document.createElement("pre");
      pre.textContent=run?"Preview is limited to 32,768 characters.":source;
      dialog.append(pre);
    } else {
      const frame=document.createElement("iframe");
      frame.setAttribute("sandbox","allow-scripts");
      frame.referrerPolicy="no-referrer";
      frame.title="Isolated preview";
      const stop=document.createElement("button");
      stop.textContent="Stop";
      stop.onclick=()=>{ frame.remove(); clearTimeout(timer); stop.disabled=true; dialog.append("Preview stopped."); };
      bar.prepend(stop);
      const nonce=Array.from(crypto.getRandomValues(new Uint8Array(16)),v=>v.toString(16).padStart(2,"0")).join("");
      const csp="default-src 'none'; connect-src 'none'; base-uri 'none'; form-action 'none'; style-src 'unsafe-inline'; worker-src blob:; script-src 'nonce-"+nonce+"'";
      frame.srcdoc='<meta http-equiv="Content-Security-Policy" content="'+csp+'"><style>body{font:16px system-ui;color-scheme:light dark;color:CanvasText;background:Canvas}pre{white-space:pre-wrap}</style><main></main><pre></pre><script nonce="'+nonce+'">('+controller.toString()+')()</script>';
      listener=e=>{
        if (e.source===frame.contentWindow && e.data==="preview-ended") {clearTimeout(timer);stop.hidden=true;}
      };
      window.addEventListener("message",listener);
      frame.onload=()=>frame.contentWindow?.postMessage({source,lang},"*");
      timer=setTimeout(()=>{frame.remove();stop.hidden=true;dialog.append("Preview timed out.");},5000);
      dialog.append(frame);
    }
    dialog.showModal();
  };
})();
