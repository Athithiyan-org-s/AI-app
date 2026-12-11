export type PdfPageSize = "A4" | "Letter";
export type PdfOrientation = "portrait" | "landscape";

export interface PdfTableSpec {
  headers: string[];
  rows: string[][];
}

export interface PdfMathSpec {
  label?: string;
  expression: string;
  result?: string;
}

export interface PdfCodeSpec {
  language?: string;
  content: string;
}

export interface PdfSectionSpec {
  heading?: string;
  level?: 1 | 2 | 3;
  pageBreak?: boolean;
  paragraphs?: string[];
  bullets?: string[];
  numbered?: string[];
  math?: PdfMathSpec[];
  table?: PdfTableSpec;
  code?: PdfCodeSpec;
}

export interface PdfLayoutSpec {
  pageSize?: PdfPageSize;
  orientation?: PdfOrientation;
  margin?: number;
  headerText?: string;
  footerText?: string;
  showPageNumbers?: boolean;
}

export interface PdfDocumentSpec {
  title: string;
  subtitle?: string;
  filename: string;
  layout?: PdfLayoutSpec;
  sections: PdfSectionSpec[];
}

export interface GeneratedPdfResult {
  bytes: Uint8Array;
  pageCount: number;
  sha256: string;
  sizeBytes: number;
  renderMs: number;
}

export interface PdfDependencies {
  // deno-lint-ignore no-explicit-any
  PDFDocument?: any;
  readFontFile?: (filename: string) => Promise<Uint8Array>;
}

const TAMIL_RUN_RE = /([\u0B80-\u0BFF]+(?:[\s\u200C\u200D.,;:!?'"()\-–—]+[\u0B80-\u0BFF]+)*)/g;

interface ScriptRun {
  text: string;
  script: "tamil" | "latin";
}

interface FontSet {
  latin: Uint8Array;
  latinBold: Uint8Array;
  mono: Uint8Array;
  tamil: Uint8Array;
  tamilBold: Uint8Array;
}

let cachedFonts: FontSet | null = null;

async function loadFonts(customReader?: (filename: string) => Promise<Uint8Array>): Promise<FontSet> {
  if (!customReader && cachedFonts) return cachedFonts;

  const readFont = customReader ?? (async (filename: string): Promise<Uint8Array> => {
    const url = new URL(`./fonts/${filename}`, import.meta.url);
    return await Deno.readFile(url);
  });

  const [latin, latinBold, mono, tamil, tamilBold] = await Promise.all([
    readFont("DejaVuSans.ttf"),
    readFont("DejaVuSans-Bold.ttf"),
    readFont("DejaVuSansMono.ttf"),
    readFont("NotoSansTamil_400Regular.ttf"),
    readFont("NotoSansTamil_700Bold.ttf"),
  ]);

  const set: FontSet = { latin, latinBold, mono, tamil, tamilBold };
  if (!customReader) cachedFonts = set;
  return set;
}

export function cleanPdfText(raw: unknown): string {
  return String(raw ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\t/g, "    ")
    // Strip ASCII control characters except newline.
    // deno-lint-ignore no-control-regex
    .replace(/[\x00-\x09\x0B-\x1F\x7F]/g, "")
    .trim();
}

export function formatMathExpression(raw: unknown): string {
  let text = cleanPdfText(raw);
  // Strip outer $ or $$ or \( \) or \[ \] wrappers when present cleanly.
  text = text
    .replace(/^\$\$([\s\S]+)\$\$$/, "$1")
    .replace(/^\\\[([\s\S]+)\\\]$/, "$1")
    .replace(/^\\\(([\s\S]+)\\\)$/, "$1")
    .replace(/^\$([^\n$]+)\$$/, "$1");

  // Translate common LaTeX commands to crisp selectable Unicode math notation.
  for (let i = 0; i < 3; i++) {
    text = text
      .replace(/\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, "($1) / ($2)")
      .replace(/\\sqrt\s*\{([^{}]+)\}/g, "√($1)");
  }
  return text
    .replace(/\\times/g, "×")
    .replace(/\\cdot/g, "·")
    .replace(/\\div/g, "÷")
    .replace(/\\pm/g, "±")
    .replace(/\\leq/g, "≤")
    .replace(/\\geq/g, "≥")
    .replace(/\\neq/g, "≠")
    .replace(/\\approx/g, "≈")
    .replace(/\\equiv/g, "≡")
    .replace(/\\infty/g, "∞")
    .replace(/\\sum/g, "∑")
    .replace(/\\int/g, "∫")
    .replace(/\\pi/g, "π")
    .replace(/\\alpha/g, "α")
    .replace(/\\beta/g, "β")
    .replace(/\\theta/g, "θ")
    .replace(/\\Delta/g, "Δ")
    .replace(/\\rightarrow|\\to/g, "→")
    .replace(/\\Rightarrow/g, "⇒")
    .replace(/\^\{2\}|\^2\b/g, "²")
    .replace(/\^\{3\}|\^3\b/g, "³")
    .replace(/\\text\s*\{([^{}]+)\}/g, "$1")
    .replace(/\\%/g, "%")
    .replace(/\\\$/g, "$")
    .replace(/\\[,;:!]/g, " ")
    .replace(/  +/g, " ")
    .trim();
}

export function splitScriptRuns(text: string): ScriptRun[] {
  const runs: ScriptRun[] = [];
  if (!text) return runs;
  let lastIndex = 0;
  for (const match of text.matchAll(TAMIL_RUN_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      runs.push({ text: text.slice(lastIndex, idx), script: "latin" });
    }
    runs.push({ text: match[0], script: "tamil" });
    lastIndex = idx + match[0].length;
  }
  if (lastIndex < text.length) {
    runs.push({ text: text.slice(lastIndex), script: "latin" });
  }
  return runs;
}

interface LayoutToken {
  text: string;
  script: "tamil" | "latin";
  width: number;
  isSpace: boolean;
}

interface WrappedLine {
  tokens: LayoutToken[];
  width: number;
}

// deno-lint-ignore no-explicit-any
function fontKeyFor(script: "tamil" | "latin", bold: boolean, mono: boolean): string {
  if (mono && script === "latin") return "Mono";
  if (script === "tamil") return bold ? "TamilBold" : "Tamil";
  return bold ? "LatinBold" : "Latin";
}

// deno-lint-ignore no-explicit-any
function tokenizeMixedText(doc: any, text: string, fontSize: number, bold: boolean, mono: boolean): LayoutToken[][] {
  const paragraphs = text.split("\n");
  return paragraphs.map((para) => {
    const tokens: LayoutToken[] = [];
    const runs = splitScriptRuns(para);
    for (const run of runs) {
      const fk = fontKeyFor(run.script, bold, mono);
      doc.font(fk).fontSize(fontSize);
      const pieces = run.text.split(/(\s+)/);
      for (const piece of pieces) {
        if (!piece) continue;
        tokens.push({
          text: piece,
          script: run.script,
          width: doc.widthOfString(piece),
          isSpace: /^\s+$/.test(piece),
        });
      }
    }
    return tokens;
  });
}

// deno-lint-ignore no-explicit-any
function layoutWrappedLines(doc: any, text: string, maxWidth: number, fontSize: number, bold = false, mono = false): WrappedLine[] {
  const lines: WrappedLine[] = [];
  const paragraphs = tokenizeMixedText(doc, text, fontSize, bold, mono);
  const safeMax = Math.max(40, maxWidth);

  for (const paraTokens of paragraphs) {
    if (!paraTokens.length) {
      lines.push({ tokens: [], width: 0 });
      continue;
    }

    let current: LayoutToken[] = [];
    let currentWidth = 0;

    for (const tok of paraTokens) {
      if (tok.isSpace) {
        if (current.length > 0 && currentWidth + tok.width <= safeMax) {
          current.push(tok);
          currentWidth += tok.width;
        }
        continue;
      }

      if (tok.width > safeMax && current.length === 0) {
        // Hard-break long unspaced tokens cleanly inside bounds.
        const fk = fontKeyFor(tok.script, bold, mono);
        doc.font(fk).fontSize(fontSize);
        let slice = "";
        for (const ch of tok.text) {
          const next = slice + ch;
          if (doc.widthOfString(next) > safeMax && slice.length > 0) {
            lines.push({
              tokens: [{ text: slice, script: tok.script, width: doc.widthOfString(slice), isSpace: false }],
              width: doc.widthOfString(slice),
            });
            slice = ch;
          } else {
            slice = next;
          }
        }
        if (slice) {
          current.push({ text: slice, script: tok.script, width: doc.widthOfString(slice), isSpace: false });
          currentWidth = doc.widthOfString(slice);
        }
        continue;
      }

      if (currentWidth + tok.width > safeMax && current.length > 0) {
        while (current.length > 0 && current[current.length - 1].isSpace) {
          const removed = current.pop()!;
          currentWidth -= removed.width;
        }
        lines.push({ tokens: current, width: currentWidth });
        current = [tok];
        currentWidth = tok.width;
      } else {
        current.push(tok);
        currentWidth += tok.width;
      }
    }

    while (current.length > 0 && current[current.length - 1].isSpace) {
      const removed = current.pop()!;
      currentWidth -= removed.width;
    }
    lines.push({ tokens: current, width: currentWidth });
  }

  return lines;
}

// deno-lint-ignore no-explicit-any
function drawSingleWrappedLine(
  // deno-lint-ignore no-explicit-any
  doc: any,
  line: WrappedLine,
  x: number,
  y: number,
  fontSize: number,
  color: string,
  bold = false,
  mono = false,
  align: "left" | "center" | "right" = "left",
  boxWidth = 0,
) {
  let cursorX = x;
  if (align === "center" && boxWidth > line.width) {
    cursorX = x + (boxWidth - line.width) / 2;
  } else if (align === "right" && boxWidth > line.width) {
    cursorX = x + (boxWidth - line.width);
  }
  // Merge consecutive tokens sharing the same font/script on this line for clean kerning and selectable text.
  const merged: Array<{ text: string; script: "tamil" | "latin"; width: number }> = [];
  for (const tok of line.tokens) {
    const prev = merged[merged.length - 1];
    if (prev && prev.script === tok.script) {
      prev.text += tok.text;
      prev.width += tok.width;
    } else {
      merged.push({ text: tok.text, script: tok.script, width: tok.width });
    }
  }
  doc.fillColor(color);
  for (const span of merged) {
    const fk = fontKeyFor(span.script, bold, mono);
    doc.font(fk).fontSize(fontSize);
    doc.text(span.text, cursorX, y, { lineBreak: false });
    cursorX += span.width;
  }
}

export function validatePdfBytes(bytes: Uint8Array): { valid: boolean; reason?: string } {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 300) {
    return { valid: false, reason: "Generated PDF is empty or too small." };
  }
  if (bytes.byteLength > 10_485_760) {
    return { valid: false, reason: "Generated PDF exceeds 10 MiB limit." };
  }
  const head = new TextDecoder("ascii").decode(bytes.subarray(0, 7));
  if (!head.startsWith("%PDF-1.")) {
    return { valid: false, reason: "Missing valid PDF header signature." };
  }
  const tailSlice = bytes.subarray(Math.max(0, bytes.byteLength - 256));
  const tail = new TextDecoder("ascii").decode(tailSlice);
  if (!tail.includes("%%EOF")) {
    return { valid: false, reason: "Missing PDF %%EOF trailer." };
  }
  return { valid: true };
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest("SHA-256", copy.buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function generatePdfDocument(
  spec: PdfDocumentSpec,
  deps: PdfDependencies = {},
): Promise<GeneratedPdfResult> {
  const t0 = performance.now();
  const fonts = await loadFonts(deps.readFontFile);

  let PDFDocCtor = deps.PDFDocument;
  if (!PDFDocCtor) {
    const mod = await import("npm:pdfkit@0.21.0");
    PDFDocCtor = mod.default || mod;
  }

  const pageSize: PdfPageSize = spec.layout?.pageSize === "Letter" ? "Letter" : "A4";
  const orientation: PdfOrientation = spec.layout?.orientation === "landscape" ? "landscape" : "portrait";
  const margin = Math.max(36, Math.min(84, spec.layout?.margin ?? 52));
  const showPageNumbers = spec.layout?.showPageNumbers !== false;
  const headerText = cleanPdfText(spec.layout?.headerText || spec.title).slice(0, 100);
  const rawFooter = cleanPdfText(spec.layout?.footerText || "");
  const isPlaceholderFooter = /\{page(?:Number)?\}|\{\s*total_?pages?\s*\}|^\s*page\s+\d*\s*(?:of\s+\d*)?\s*$/i.test(rawFooter);
  const footerText = (!rawFooter || isPlaceholderFooter ? "ThinkFrame AI · Generated Document" : rawFooter).slice(0, 100);

  const chunks: Uint8Array[] = [];
  const doc = new PDFDocCtor({
    size: pageSize.toUpperCase(),
    layout: orientation,
    margin,
    bufferPages: true,
    font: fonts.latin,
    info: {
      Title: spec.title,
      Author: "ThinkFrame AI (TFM-8B)",
      Creator: "ThinkFrame AI Document Engine",
      Producer: "ThinkFrame AI PDF Generator",
    },
  });

  doc.registerFont("Latin", fonts.latin);
  doc.registerFont("LatinBold", fonts.latinBold);
  doc.registerFont("Mono", fonts.mono);
  doc.registerFont("Tamil", fonts.tamil);
  doc.registerFont("TamilBold", fonts.tamilBold);

  const donePromise = new Promise<void>((resolve, reject) => {
    doc.on("data", (chunk: Uint8Array) => chunks.push(new Uint8Array(chunk)));
    doc.on("end", () => resolve());
    doc.on("error", (err: Error) => reject(err));
  });

  const COLORS = {
    ink: "#17251C",
    muted: "#59695F",
    accent: "#286749",
    accentSoft: "#EEF3EF",
    surface: "#F8FAF8",
    border: "#D6E0D8",
    white: "#FFFFFF",
  };

  const contentWidth = () => doc.page.width - margin * 2;
  const bottomLimit = () => doc.page.height - margin - 26;
  let cursorY = margin;

  const startNewPage = () => {
    const range = doc.bufferedPageRange();
    if (range.count >= 50) {
      throw new Error("Generated PDF exceeded 50-page limit.");
    }
    doc.addPage();
    cursorY = margin + 10;
  };

  const ensureSpace = (needed: number) => {
    if (cursorY + needed > bottomLimit()) {
      startNewPage();
    }
  };

  const drawTextLines = (
    text: string,
    opts: {
      x?: number;
      width?: number;
      fontSize?: number;
      lineGap?: number;
      color?: string;
      bold?: boolean;
      mono?: boolean;
      after?: number;
      keepTogether?: boolean;
    } = {},
  ) => {
    const x = opts.x ?? margin;
    const width = opts.width ?? contentWidth();
    const fontSize = opts.fontSize ?? 11;
    const lineHeight = fontSize * 1.48 + (opts.lineGap ?? 0);
    const lines = layoutWrappedLines(doc, text, width, fontSize, opts.bold, opts.mono);
    if (opts.keepTogether && lines.length * lineHeight < bottomLimit() - margin) {
      ensureSpace(lines.length * lineHeight);
    }
    for (const line of lines) {
      ensureSpace(lineHeight);
      if (line.tokens.length > 0) {
        drawSingleWrappedLine(doc, line, x, cursorY, fontSize, opts.color ?? COLORS.ink, opts.bold, opts.mono);
      }
      cursorY += lineHeight;
    }
    cursorY += opts.after ?? 6;
  };

  // Document Header Banner
  const titleLines = layoutWrappedLines(doc, spec.title, contentWidth(), 21, true, false);
  for (const line of titleLines) {
    drawSingleWrappedLine(doc, line, margin, cursorY, 21, COLORS.ink, true, false);
    cursorY += 29;
  }

  if (spec.subtitle) {
    drawTextLines(spec.subtitle, { fontSize: 11.5, color: COLORS.muted, bold: false, after: 8 });
  }

  // Accent divider rule under title
  doc.save();
  doc.strokeColor(COLORS.accent).lineWidth(1.5).moveTo(margin, cursorY).lineTo(margin + contentWidth(), cursorY).stroke();
  doc.restore();
  cursorY += 16;

  // Render structured sections
  for (let sIdx = 0; sIdx < spec.sections.length; sIdx++) {
    const section = spec.sections[sIdx];
    if (section.pageBreak && sIdx > 0 && cursorY > margin + 24) {
      startNewPage();
    }
    if (section.heading) {
      const level = section.level ?? 2;
      const hSize = level === 1 ? 16 : level === 2 ? 13.5 : 12;
      const hHeight = hSize * 1.45;
      // Orphan heading guard: keep heading + at least 36pt of following content on same page.
      ensureSpace(hHeight + 36);
      drawTextLines(section.heading, {
        fontSize: hSize,
        color: COLORS.accent,
        bold: true,
        after: 5,
      });
    }

    for (const para of section.paragraphs ?? []) {
      const clean = formatMathInProse(para);
      if (clean) {
        drawTextLines(clean, { fontSize: 10.8, color: COLORS.ink, after: 7 });
      }
    }

    for (const bullet of section.bullets ?? []) {
      const clean = formatMathInProse(bullet);
      if (!clean) continue;
      ensureSpace(20);
      doc.fillColor(COLORS.accent).font("LatinBold").fontSize(11).text("•", margin + 6, cursorY, { lineBreak: false });
      drawTextLines(clean, { x: margin + 20, width: contentWidth() - 20, fontSize: 10.8, color: COLORS.ink, after: 4 });
    }

    const numbered = section.numbered ?? [];
    for (let idx = 0; idx < numbered.length; idx++) {
      const clean = formatMathInProse(numbered[idx]);
      if (!clean) continue;
      ensureSpace(20);
      doc.fillColor(COLORS.accent).font("LatinBold").fontSize(10.8).text(`${idx + 1}.`, margin + 4, cursorY, { lineBreak: false });
      drawTextLines(clean, { x: margin + 24, width: contentWidth() - 24, fontSize: 10.8, color: COLORS.ink, after: 4 });
    }

    for (const eq of section.math ?? []) {
      const exprText = formatMathExpression(eq.expression);
      const resText = eq.result ? formatMathExpression(eq.result) : "";
      const labelText = eq.label ? cleanPdfText(eq.label) : "";
      const fullLine = resText && !exprText.includes("=") ? `${exprText} = ${resText}` : exprText;
      if (!fullLine) continue;

      const boxPadX = 14;
      const boxPadY = 9;
      const innerW = contentWidth() - boxPadX * 2;
      const labelLines = labelText ? layoutWrappedLines(doc, labelText, innerW, 9.5, true, false) : [];
      const exprLines = layoutWrappedLines(doc, fullLine, innerW, 11.5, true, false);
      const boxH = boxPadY * 2 + labelLines.length * 14 + exprLines.length * 18 + (labelLines.length ? 3 : 0);

      ensureSpace(boxH + 8);
      doc.save();
      doc.fillColor(COLORS.accentSoft).roundedRect(margin, cursorY, contentWidth(), boxH, 4).fill();
      doc.fillColor(COLORS.accent).rect(margin, cursorY, 3.5, boxH).fill();
      doc.restore();

      let y = cursorY + boxPadY;
      for (const l of labelLines) {
        drawSingleWrappedLine(doc, l, margin + boxPadX, y, 9.5, COLORS.muted, true, false);
        y += 14;
      }
      if (labelLines.length) y += 3;
      for (const l of exprLines) {
        drawSingleWrappedLine(doc, l, margin + boxPadX, y, 11.5, COLORS.ink, true, false, "center", innerW);
        y += 18;
      }
      cursorY += boxH + 10;
    }

    if (section.code && section.code.content.trim()) {
      const codeLines = layoutWrappedLines(doc, cleanPdfText(section.code.content), contentWidth() - 20, 9.2, false, true);
      const lang = cleanPdfText(section.code.language || "code").toLowerCase();
      const headerH = 20;
      const lineH = 13.5;
      const maxChunkLines = Math.max(4, Math.floor((bottomLimit() - margin - 40) / lineH));

      for (let start = 0; start < codeLines.length; start += maxChunkLines) {
        const slice = codeLines.slice(start, start + maxChunkLines);
        const cardH = (start === 0 ? headerH : 8) + slice.length * lineH + 10;
        ensureSpace(cardH + 8);

        doc.save();
        doc.fillColor(COLORS.surface).strokeColor(COLORS.border).lineWidth(0.75)
          .roundedRect(margin, cursorY, contentWidth(), cardH, 4).fillAndStroke();
        if (start === 0) {
          doc.fillColor(COLORS.accentSoft).rect(margin, cursorY, contentWidth(), headerH).fill();
          doc.fillColor(COLORS.muted).font("Mono").fontSize(8.5).text(lang, margin + 10, cursorY + 6, { lineBreak: false });
        }
        doc.restore();

        let cy = cursorY + (start === 0 ? headerH + 6 : 8);
        for (const l of slice) {
          drawSingleWrappedLine(doc, l, margin + 10, cy, 9.2, COLORS.ink, false, true);
          cy += lineH;
        }
        cursorY += cardH + 8;
      }
    }

    if (section.table && section.table.headers.length > 0) {
      const colCount = section.table.headers.length;
      const colW = contentWidth() / colCount;
      const padX = 6;
      const padY = 6;
      const cellW = Math.max(24, colW - padX * 2);

      const measureRow = (cells: string[], bold: boolean) => {
        const wrappedCells = cells.map((c) => layoutWrappedLines(doc, formatMathInProse(c), cellW, 9.5, bold, false));
        const maxLines = Math.max(1, ...wrappedCells.map((lines) => lines.length));
        return { wrappedCells, height: padY * 2 + maxLines * 13.8 };
      };

      const headerMeasured = measureRow(section.table.headers, true);
      const drawTableHeader = () => {
        ensureSpace(headerMeasured.height + 24);
        doc.save();
        doc.fillColor(COLORS.accentSoft).rect(margin, cursorY, contentWidth(), headerMeasured.height).fill();
        doc.strokeColor(COLORS.border).lineWidth(0.6).rect(margin, cursorY, contentWidth(), headerMeasured.height).stroke();
        for (let c = 1; c < colCount; c++) {
          const lx = margin + c * colW;
          doc.moveTo(lx, cursorY).lineTo(lx, cursorY + headerMeasured.height).stroke();
        }
        doc.restore();

        for (let c = 0; c < colCount; c++) {
          let cy = cursorY + padY;
          for (const line of headerMeasured.wrappedCells[c]) {
            drawSingleWrappedLine(doc, line, margin + c * colW + padX, cy, 9.5, COLORS.ink, true, false);
            cy += 13.8;
          }
        }
        cursorY += headerMeasured.height;
      };

      drawTableHeader();

      for (let r = 0; r < section.table.rows.length; r++) {
        const row = section.table.rows[r];
        const measured = measureRow(row, false);
        if (cursorY + measured.height > bottomLimit()) {
          startNewPage();
          drawTableHeader();
        }
        doc.save();
        doc.fillColor(r % 2 === 1 ? COLORS.surface : COLORS.white)
          .rect(margin, cursorY, contentWidth(), measured.height).fill();
        doc.strokeColor(COLORS.border).lineWidth(0.5)
          .rect(margin, cursorY, contentWidth(), measured.height).stroke();
        for (let c = 1; c < colCount; c++) {
          const lx = margin + c * colW;
          doc.moveTo(lx, cursorY).lineTo(lx, cursorY + measured.height).stroke();
        }
        doc.restore();

        for (let c = 0; c < colCount; c++) {
          let cy = cursorY + padY;
          for (const line of measured.wrappedCells[c]) {
            drawSingleWrappedLine(doc, line, margin + c * colW + padX, cy, 9.5, COLORS.ink, false, false);
            cy += 13.8;
          }
        }
        cursorY += measured.height;
      }
      cursorY += 10;
    }

    cursorY += 4;
  }

  // Stamp running headers (page 2+) and footers / page numbers on all pages without triggering extra pages.
  const pageRange = doc.bufferedPageRange();
  const totalPages = pageRange.count;
  for (let i = 0; i < totalPages; i++) {
    doc.switchToPage(pageRange.start + i);
    const savedBottom = doc.page.margins.bottom;
    doc.page.margins.bottom = 0;
    const pW = doc.page.width - margin * 2;

    if (i > 0 && headerText) {
      const headLines = layoutWrappedLines(doc, headerText, pW, 8.5, false, false);
      if (headLines[0]) {
        drawSingleWrappedLine(doc, headLines[0], margin, margin - 22, 8.5, COLORS.muted, false, false);
      }
      doc.save();
      doc.strokeColor(COLORS.border).lineWidth(0.5)
        .moveTo(margin, margin - 8).lineTo(doc.page.width - margin, margin - 8).stroke();
      doc.restore();
    }

    const footY = doc.page.height - margin + 6;
    doc.save();
    doc.strokeColor(COLORS.border).lineWidth(0.5)
      .moveTo(margin, footY - 6).lineTo(doc.page.width - margin, footY - 6).stroke();
    doc.restore();

    if (footerText) {
      const fLines = layoutWrappedLines(doc, footerText, pW * 0.7, 8.5, false, false);
      if (fLines[0]) {
        drawSingleWrappedLine(doc, fLines[0], margin, footY, 8.5, COLORS.muted, false, false);
      }
    }
    if (showPageNumbers) {
      const label = `Page ${i + 1} of ${totalPages}`;
      doc.font("Latin").fontSize(8.5).fillColor(COLORS.muted);
      const lw = doc.widthOfString(label);
      doc.text(label, doc.page.width - margin - lw, footY, { lineBreak: false });
    }
    doc.page.margins.bottom = savedBottom;
  }

  doc.flushPages();
  doc.end();
  await donePromise;

  const totalLen = chunks.reduce((sum, c) => sum + c.byteLength, 0);
  const bytes = new Uint8Array(totalLen);
  let pos = 0;
  for (const c of chunks) {
    bytes.set(c, pos);
    pos += c.byteLength;
  }

  const check = validatePdfBytes(bytes);
  if (!check.valid) {
    throw new Error(check.reason || "PDF validation failed.");
  }

  const sha256 = await sha256Hex(bytes);
  return {
    bytes,
    pageCount: totalPages,
    sha256,
    sizeBytes: bytes.byteLength,
    renderMs: Math.round(performance.now() - t0),
  };
}

function formatMathInProse(raw: string): string {
  const clean = cleanPdfText(raw);
  if (!clean) return "";
  // Only rewrite explicit \(...\) / \[...\] / $$...$$ inline LaTeX markers in prose, leaving currency like $100 untouched.
  return clean
    .replace(/\$\$([^$]+)\$\$/g, (_, expr) => formatMathExpression(expr))
    .replace(/\\\[([^\]]+)\\\]/g, (_, expr) => formatMathExpression(expr))
    .replace(/\\\(([^)]+)\\\)/g, (_, expr) => formatMathExpression(expr));
}
