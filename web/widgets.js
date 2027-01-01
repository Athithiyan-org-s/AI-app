/**
 * ThinkFrame AI — Safe declarative interactive widget & chart renderer.
 * Zero eval() / zero arbitrary JS execution. Validates all schemas strictly.
 */
(function () {
  "use strict";

  const CALC_FUNCS = {
    emi(v) {
      const p = Math.max(0, Number(v.principal) || 0);
      const r = Math.max(0, Number(v.rate) || 0) / 1200;
      const n = Math.max(1, Math.round(Number(v.months) || 12));
      const emi = r === 0 ? p / n : (p * r) / -Math.expm1(-n * Math.log1p(r));
      const total = emi * n;
      return [
        { label: "Monthly EMI", value: emi.toFixed(2) },
        { label: "Total Interest", value: (total - p).toFixed(2) },
        { label: "Total Payment", value: total.toFixed(2) },
      ];
    },
    discount(v) {
      const price = Math.max(0, Number(v.price) || 0);
      const pct = Math.min(100, Math.max(0, Number(v.discount) || 0));
      const saved = (price * pct) / 100;
      return [
        { label: "You Save", value: saved.toFixed(2) },
        { label: "Final Price", value: (price - saved).toFixed(2) },
      ];
    },
    compound_interest(v) {
      const p = Math.max(0, Number(v.principal) || 0);
      const r = Math.max(0, Number(v.rate) || 0) / 100;
      const t = Number(v.years);
      const n = Math.max(1, Number(v.compounds_per_year) || 12);
      const amount = p * Math.pow(1 + r / n, n * t);
      return [
        { label: "Future Value", value: amount.toFixed(2) },
        { label: "Interest Earned", value: (amount - p).toFixed(2) },
      ];
    },
    percentage(v) {
      const part = Number(v.part) || 0;
      const total = Number(v.total) || 1;
      return [
        { label: "Percentage", value: `${((part / total) * 100).toFixed(2)}%` },
      ];
    },
    bmi(v) {
      const kg = Math.max(1, Number(v.weight_kg) || 70);
      const m = Math.max(0.5, (Number(v.height_cm) || 170) / 100);
      const bmi = kg / (m * m);
      const cat = bmi < 18.5 ? "Underweight" : bmi < 25 ? "Normal" : bmi < 30 ? "Overweight" : "Obese";
      return [
        { label: "BMI", value: bmi.toFixed(1) },
        { label: "Category", value: cat },
      ];
    },
  };

  const allowedFields = {
    emi:["principal","rate","months"], discount:["price","discount"],
    compound_interest:["principal","rate","years","compounds_per_year"],
    percentage:["part","total"], bmi:["height_cm","weight_kg"]
  };
  const labelOK = s => typeof s === "string" && s.trim().length > 0 && s.trim().length <= 100;
  const numberOK = n => Number.isFinite(n) && Math.abs(n) <= 1e15;
  const titleOK = spec => spec && (spec.title === undefined || labelOK(spec.title));

  function renderCalculator(spec) {
    if (!titleOK(spec) || typeof spec.calculator !== "string" || !Object.hasOwn(allowedFields,spec.calculator)) return null;
    const fields = spec.fields;
    if (!Array.isArray(fields) || !fields.length || fields.length > 8 ||
        !fields.every(f => f && allowedFields[spec.calculator].includes(f.key) &&
          (f.label === undefined || labelOK(f.label)) &&
          ["default","min","max","step"].every(k => f[k] === undefined || numberOK(f[k]))) ||
        new Set(fields.map(f=>f.key)).size !== fields.length) return null;
    const fn = CALC_FUNCS[spec.calculator];
    if (!fn || !Array.isArray(spec.fields)) return null;
    const card = document.createElement("div");
    card.className = "tf-widget-card";
    const title = document.createElement("h4");
    title.className = "tf-widget-title";
    title.textContent = String(spec.title || "Interactive Calculator");
    card.append(title);

    const grid = document.createElement("div");
    grid.className = "tf-calc-grid";
    const outputs = document.createElement("div");
    outputs.className = "tf-calc-outputs";
    outputs.setAttribute("role", "status");
    const values = {};
    const inputs = [];

    const update = () => {
      inputs.forEach(({ key, el }) => { values[key] = Number(el.value); });
      if (inputs.some(({el}) => !el.value || !el.validity.valid || !numberOK(el.valueAsNumber)) ||
          (spec.calculator === "percentage" && !values.total)) {
        outputs.textContent = "Enter valid values to calculate.";
        return;
      }
      const res = fn(values);
      if (res.some(item=>/Infinity|NaN/.test(item.value))) {
        outputs.textContent = "These values are outside the calculator range.";
        return;
      }
      outputs.replaceChildren();
      res.forEach(item => {
        const span = document.createElement("span");
        span.className = "tf-calc-out";
        span.append(String(item.label) + ":");
        const strong = document.createElement("strong");
        strong.textContent = String(item.value);
        span.append(strong);
        outputs.append(span);
      });
    };

    // Legacy responses sometimes omitted required fields. Ask for the values explicitly.
    const missing = allowedFields[spec.calculator].filter(key => !fields.some(f => f.key === key));
    fields.concat(missing.map(key => ({key, label:key.replaceAll("_"," ")}))).forEach(f => {
      const key = String(f.key || "");
      if (!key) return;
      const wrap = document.createElement("label");
      wrap.className = "tf-calc-field";
      wrap.textContent = String(f.label || key);
      const inp = document.createElement("input");
      inp.type = "number";
      const whole = key === "months" || key === "compounds_per_year";
      inp.required = true;
      inp.step = whole ? "1" : String(f.step ?? "any");
      if (spec.calculator !== "percentage") {
        const minimum = whole || key === "weight_kg" ? 1 : key === "height_cm" ? 50 : 0;
        inp.min = String(Math.max(minimum, f.min ?? minimum));
      } else if (f.min != null) inp.min = String(f.min);
      if (key === "discount") inp.max = String(Math.min(100, f.max ?? 100));
      else if (f.max != null) inp.max = String(f.max);
      inp.value = String(f.default ?? "");
      inp.addEventListener("input", update);
      wrap.append(inp);
      grid.append(wrap);
      inputs.push({ key, el: inp });
    });

    card.append(grid, outputs);
    update();
    return card;
  }

  function renderChart(spec) {
    if (!titleOK(spec) || !Array.isArray(spec.data) || !spec.data.length || spec.data.length > 24 ||
        !["bar","line","pie"].includes(spec.chart ?? "bar") ||
        (["line","pie"].includes(spec.chart) && spec.data.length < 2) ||
        !spec.data.every(d => d && labelOK(d.label) && numberOK(d.value) &&
          (spec.chart !== "pie" || d.value > 0))) return null;
    const rows = spec.data;

    const card = document.createElement("div");
    card.className = "tf-widget-card";
    const title = document.createElement("h4");
    title.className = "tf-widget-title";
    title.textContent = String(spec.title || "Chart");
    card.append(title);

    const W = 560;
    const H = 220;
    const padL = 44;
    const padR = 16;
    const padT = 16;
    const padB = 34;
    const maxVal = Math.max(0,...rows.map(r=>r.value));
    const minVal = Math.min(0,...rows.map(r=>r.value));
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("class", "tf-chart-svg");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", title.textContent);

    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const slotW = plotW / rows.length;

    const yAt = value => padT + (maxVal-value) / (maxVal-minVal || 1) * plotH;
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "View data";
    details.append(summary);
    rows.forEach(row => {
      const line = document.createElement("div");
      line.textContent = row.label + ": " + row.value;
      details.append(line);
    });
    if (spec.chart === "pie") {
      const total = rows.reduce((acc, r) => acc + Math.max(0, r.value), 0) || 1;
      const palette = ["#10a37f", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899"];
      const cx = 120;
      const cy = 110;
      const radius = 82;
      let angle = -Math.PI / 2;
      rows.forEach((r, i) => {
        const val = Math.max(0, r.value);
        const slice = (val / total) * Math.PI * 2;
        const x1 = cx + radius * Math.cos(angle);
        const y1 = cy + radius * Math.sin(angle);
        angle += slice;
        const x2 = cx + radius * Math.cos(angle);
        const y2 = cy + radius * Math.sin(angle);
        const largeArc = slice > Math.PI ? 1 : 0;
        const path = document.createElementNS(svgNS, "path");
        path.setAttribute("d", `M ${cx} ${cy} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${radius} ${radius} 0 ${largeArc} 1 ${x2.toFixed(1)} ${y2.toFixed(1)} Z`);
        path.setAttribute("fill", palette[i % palette.length]);
        const tip = document.createElementNS(svgNS, "title");
        tip.textContent = `${r.label}: ${r.value} (${((val / total) * 100).toFixed(1)}%)`;
        path.append(tip);
        svg.append(path);
        const ly = 30 + i * 20;
        if (ly < H - 10) {
          const sw = document.createElementNS(svgNS, "rect");
          sw.setAttribute("x", "240");
          sw.setAttribute("y", String(ly - 9));
          sw.setAttribute("width", "10");
          sw.setAttribute("height", "10");
          sw.setAttribute("rx", "2");
          sw.setAttribute("fill", palette[i % palette.length]);
          const lt = document.createElementNS(svgNS, "text");
          lt.setAttribute("x", "256");
          lt.setAttribute("y", String(ly));
          lt.setAttribute("font-size", "11");
          lt.setAttribute("fill", "currentColor");
          lt.textContent = `${r.label.slice(0, 18)}: ${r.value} (${((val / total) * 100).toFixed(0)}%)`;
          svg.append(sw, lt);
        }
      });
      card.append(svg, details);
      return card;
    }

    const axis = document.createElementNS(svgNS,"line");
    axis.setAttribute("x1",padL);
    axis.setAttribute("x2",W-padR);
    axis.setAttribute("y1",yAt(0).toFixed(1));
    axis.setAttribute("y2",yAt(0).toFixed(1));
    axis.setAttribute("stroke","currentColor");
    axis.setAttribute("opacity","0.4");
    svg.append(axis);
    if (spec.chart === "line") {
      const pts = rows.map((r, i) => {
        const x = padL + i * slotW + slotW / 2;
        const y = yAt(r.value);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      });
      const poly = document.createElementNS(svgNS, "polyline");
      poly.setAttribute("points", pts.join(" "));
      poly.setAttribute("fill", "none");
      poly.setAttribute("stroke", "#10a37f");
      poly.setAttribute("stroke-width", "2.5");
      svg.append(poly);
      rows.forEach((r, i) => {
        const x = padL + i * slotW + slotW / 2;
        const y = yAt(r.value);
        const dot = document.createElementNS(svgNS, "circle");
        dot.setAttribute("cx", x.toFixed(1));
        dot.setAttribute("cy", y.toFixed(1));
        dot.setAttribute("r", "3.5");
        dot.setAttribute("fill", "#10a37f");
        svg.append(dot);
      });
    } else {
      rows.forEach((r, i) => {
        const barW = Math.max(8, slotW * 0.62);
        const h = Math.abs(yAt(r.value)-yAt(0));
        const x = padL + i * slotW + (slotW - barW) / 2;
        const y = Math.min(yAt(0),yAt(r.value));
        const rect = document.createElementNS(svgNS, "rect");
        rect.setAttribute("x", x.toFixed(1));
        rect.setAttribute("y", y.toFixed(1));
        rect.setAttribute("width", barW.toFixed(1));
        rect.setAttribute("height", h.toFixed(1));
        rect.setAttribute("rx", "4");
        rect.setAttribute("fill", "#10a37f");
        const tip = document.createElementNS(svgNS, "title");
        tip.textContent = `${r.label}: ${r.value}`;
        rect.append(tip);
        svg.append(rect);
      });
    }

    rows.forEach((r, i) => {
      const x = padL + i * slotW + slotW / 2;
      const lbl = document.createElementNS(svgNS, "text");
      lbl.setAttribute("x", x.toFixed(1));
      lbl.setAttribute("y", String(H - 12));
      lbl.setAttribute("text-anchor", "middle");
      lbl.setAttribute("font-size", "10");
      lbl.setAttribute("fill", "currentColor");
      lbl.textContent = r.label.slice(0, 10);
      svg.append(lbl);
    });

    card.append(svg, details);
    return card;
  }

  function renderWritingArtifact(rawText, titleHint = "Draft") {
    const text = String(rawText || "").trim();
    if (!text) return null;
    const card = document.createElement("div");
    card.className = "tf-writing-artifact";

    const header = document.createElement("div");
    header.className = "tf-writing-header";
    const titleEl = document.createElement("span");
    titleEl.className = "tf-writing-title";
    titleEl.textContent = String(titleHint || "Draft");

    const actions = document.createElement("div");
    actions.className = "tf-writing-actions";

    const bodyView = document.createElement("pre");
    bodyView.className = "tf-writing-body";
    bodyView.textContent = text;

    const editor = document.createElement("textarea");
    editor.className = "tf-writing-editor";
    editor.value = text;
    editor.hidden = true;
    editor.setAttribute("aria-label", `Edit ${titleHint}`);

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "action-btn";
    copyBtn.textContent = "Copy";
    copyBtn.onclick = async () => {
      const current = editor.hidden ? bodyView.textContent : editor.value;
      try {
        await navigator.clipboard.writeText(current || "");
        copyBtn.textContent = "Copied";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
      } catch {
        copyBtn.textContent = "Failed";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
      }
    };

    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "action-btn";
    editBtn.textContent = "Edit";
    editBtn.onclick = () => {
      const enteringEdit = editor.hidden;
      if (enteringEdit) {
        editor.value = bodyView.textContent;
        editor.hidden = false;
        bodyView.hidden = true;
        editBtn.textContent = "Done";
        editor.focus();
      } else {
        bodyView.textContent = editor.value;
        editor.hidden = true;
        bodyView.hidden = false;
        editBtn.textContent = "Edit";
      }
    };

    const dlBtn = document.createElement("button");
    dlBtn.type = "button";
    dlBtn.className = "action-btn";
    dlBtn.textContent = "Download";
    dlBtn.onclick = () => {
      const current = editor.hidden ? bodyView.textContent : editor.value;
      const slug = String(titleHint || "artifact").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "artifact";
      const blob = new Blob([current || ""], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${slug}.md`;
      a.click();
      URL.revokeObjectURL(url);
    };

    actions.append(editBtn, copyBtn, dlBtn);
    header.append(titleEl, actions);
    card.append(header, bodyView, editor);
    return card;
  }

  function renderChecklist(spec) {
    if (!titleOK(spec) || !Array.isArray(spec.items) || !spec.items.length || spec.items.length > 40 ||
        !spec.items.every(it => labelOK(it) || (it && labelOK(it.label || it.text) &&
          (it.done === undefined || typeof it.done === "boolean")))) return null;
    const card = document.createElement("div");
    card.className = "tf-widget-card";
    const head = document.createElement("div");
    head.style.cssText = "display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;";
    const title = document.createElement("h4");
    title.className = "tf-widget-title";
    title.style.margin = "0";
    title.textContent = String(spec.title || "Checklist");
    const prog = document.createElement("span");
    prog.style.cssText = "font-size:12px;color:var(--muted);";
    head.append(title, prog);
    const list = document.createElement("div");
    list.style.cssText = "display:flex;flex-direction:column;gap:6px;";
    const boxes = [];
    const updateProgress = () => {
      const done = boxes.filter(b => b.checked).length;
      prog.textContent = `${done} / ${boxes.length} completed`;
    };
    spec.items.slice(0, 40).forEach(item => {
      const labelTxt = typeof item === "string" ? item : String(item.label || item.text || "");
      if (!labelTxt) return;
      const row = document.createElement("label");
      row.style.cssText = "display:flex;align-items:center;gap:8px;font-size:14px;cursor:pointer;";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = Boolean(item && item.done);
      cb.addEventListener("change", updateProgress);
      const span = document.createElement("span");
      span.textContent = labelTxt;
      row.append(cb, span);
      list.append(row);
      boxes.push(cb);
    });
    if (!boxes.length) return null;
    updateProgress();
    card.append(head, list);
    return card;
  }

  function enhanceContainer(root) {
    if (!root || typeof root.querySelectorAll !== "function") return;
    root.querySelectorAll("pre code.language-thinkframe-widget, pre code.language-thinkframe-chart, pre code.language-thinkframe-checklist").forEach(code => {
      const pre = code.closest("pre");
      if (!pre || pre.dataset.tfEnhanced === "1") return;
      try {
        const spec = JSON.parse(code.textContent || "");
        const el = code.classList.contains("language-thinkframe-chart")
          ? renderChart(spec)
          : code.classList.contains("language-thinkframe-checklist")
            ? renderChecklist(spec)
            : renderCalculator(spec);
        if (el) {
          pre.dataset.tfEnhanced = "1";
          const wrap = pre.closest(".code-card") || pre.closest(".code-block") || pre;
          wrap.replaceWith(el);
        }
      } catch {
        // Invalid JSON falls back safely to standard code block
      }
    });
    root.querySelectorAll("pre code.language-writing, pre code.language-thinkframe-writing, pre code.language-prompt").forEach(code => {
      const pre = code.closest("pre");
      if (!pre || pre.dataset.tfEnhanced === "1") return;
      const raw = code.textContent || "";
      const firstLine = raw.split(/\r?\n/, 1)[0] || "";
      let title = code.classList.contains("language-prompt") ? "Development Prompt" : "Writing Artifact";
      let body = raw;
      if (/^#\s+/.test(firstLine)) {
        title = firstLine.replace(/^#+\s*/, "").slice(0, 80);
      }
      const el = renderWritingArtifact(body, title);
      if (el) {
        pre.dataset.tfEnhanced = "1";
        const wrap = pre.closest(".code-block") || pre;
        wrap.replaceWith(el);
      }
    });
  }

  window.ThinkFrameWidgets = {
    enhanceContainer,
    renderCalculator,
    renderChart,
    renderChecklist,
    renderWritingArtifact,
    supportedCalculators: Object.keys(CALC_FUNCS),
  };
})();
