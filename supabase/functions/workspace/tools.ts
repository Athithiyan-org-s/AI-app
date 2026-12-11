import { cleanPdfText, generatePdfDocument, type PdfDependencies, type PdfDocumentSpec, type PdfSectionSpec } from "./pdf.ts";

export type ArtifactFormat = "pdf" | "docx" | "xlsx" | "pptx" | "csv" | "txt" | "md" | "json";

export interface RegisteredTool {
  name: string;
  format: ArtifactFormat;
  mimeType: string;
  extension: string;
  enabled: boolean;
  status: "implemented" | "planned";
  description: string;
  ollamaSchema?: Record<string, unknown>;
}

export interface ToolCallRequest {
  id?: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface ToolIntentAnalysis {
  wantsFile: boolean;
  requestedFormat: ArtifactFormat | null;
  unsupportedFormat: ArtifactFormat | null;
  toolName: string | null;
  wantsTamil: boolean;
}

export class ToolValidationError extends Error {
  code: string;
  constructor(code: string, message: string) {
    super(message);
    this.code = code;
  }
}

export const TOOL_REGISTRY: Record<string, RegisteredTool> = {
  generate_pdf: {
    name: "generate_pdf",
    format: "pdf",
    mimeType: "application/pdf",
    extension: ".pdf",
    enabled: true,
    status: "implemented",
    description:
      "Create a real, multi-page, Unicode (English and Tamil) downloadable PDF document with titles, headings, paragraphs, bullet/numbered lists, mathematical equations, code blocks, formatted tables, running headers/footers, and page numbers.",
    ollamaSchema: {
      type: "function",
      function: {
        name: "generate_pdf",
        description: "Generate a downloadable PDF document from structured sections.",
        parameters: {
          type: "object",
          required: ["title", "sections"],
          properties: {
            title: { type: "string" },
            subtitle: { type: "string" },
            filename: { type: "string" },
            layout: {
              type: "object",
              properties: {
                page_size: { type: "string", enum: ["A4", "Letter"] },
                orientation: { type: "string", enum: ["portrait", "landscape"] },
                footer_text: { type: "string" },
                show_page_numbers: { type: "boolean" },
              },
            },
            sections: {
              type: "array",
              items: {
                type: "object",
                properties: {
                  heading: { type: "string" },
                  page_break: { type: "boolean" },
                  paragraphs: { type: "array", items: { type: "string" } },
                  bullets: { type: "array", items: { type: "string" } },
                  numbered: { type: "array", items: { type: "string" } },
                  math: {
                    type: "array",
                    items: {
                      type: "object",
                      required: ["expression"],
                      properties: {
                        label: { type: "string" },
                        expression: { type: "string" },
                        result: { type: "string" },
                      },
                    },
                  },
                  table: {
                    type: "object",
                    required: ["headers", "rows"],
                    properties: {
                      headers: { type: "array", items: { type: "string" } },
                      rows: { type: "array", items: { type: "array", items: { type: "string" } } },
                    },
                  },
                  code: {
                    type: "object",
                    required: ["content"],
                    properties: {
                      language: { type: "string" },
                      content: { type: "string" },
                    },
                  },
                },
              },
            },
          },
        },
      },
    },
  },
  generate_docx: {
    name: "generate_docx",
    format: "docx",
    mimeType: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    extension: ".docx",
    enabled: false,
    status: "planned",
    description: "Generate a Microsoft Word (.docx) document (not yet enabled).",
  },
  generate_xlsx: {
    name: "generate_xlsx",
    format: "xlsx",
    mimeType: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    extension: ".xlsx",
    enabled: false,
    status: "planned",
    description: "Generate an Excel (.xlsx) workbook (not yet enabled).",
  },
  generate_pptx: {
    name: "generate_pptx",
    format: "pptx",
    mimeType: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    extension: ".pptx",
    enabled: false,
    status: "planned",
    description: "Generate a PowerPoint (.pptx) presentation (not yet enabled).",
  },
  generate_csv: {
    name: "generate_csv",
    format: "csv",
    mimeType: "text/csv",
    extension: ".csv",
    enabled: false,
    status: "planned",
    description: "Generate a CSV dataset (not yet enabled).",
  },
  generate_txt: {
    name: "generate_txt",
    format: "txt",
    mimeType: "text/plain",
    extension: ".txt",
    enabled: false,
    status: "planned",
    description: "Generate a plain text (.txt) file (not yet enabled).",
  },
  generate_markdown: {
    name: "generate_markdown",
    format: "md",
    mimeType: "text/markdown",
    extension: ".md",
    enabled: false,
    status: "planned",
    description: "Generate a Markdown (.md) file (not yet enabled).",
  },
  generate_json: {
    name: "generate_json",
    format: "json",
    mimeType: "application/json",
    extension: ".json",
    enabled: false,
    status: "planned",
    description: "Generate a JSON (.json) file (not yet enabled).",
  },
};

export function listEnabledOllamaTools(): Record<string, unknown>[] {
  return Object.values(TOOL_REGISTRY)
    .filter((t) => t.enabled && t.ollamaSchema)
    .map((t) => t.ollamaSchema!);
}

export function analyzeToolRequest(message: string, history: Array<{ role: string; content: string }> = []): ToolIntentAnalysis {
  const raw = message.trim();
  const lower = raw.toLowerCase();

  // Do not confuse uploaded/inline attached filenames or analysis questions with generation requests.
  const isAnalysisOfUpload = /\b(?:summarize|analyze|explain|read|review|extract|inspect)\s+(?:(?:this|the|my|our|an?|uploaded|attached)\s+)+(?:pdf|file|document)\b/i.test(lower);

  const wantsPdfExplicit =
    /\bpdf\b/i.test(lower) ||
    /(?:பிடிஎஃப்|pdf\s*கோப்பு)/i.test(raw);

  const fileActionVerb =
    /\b(?:create|generate|make|build|produce|export|save|prepare|give\s+me|download(?:able)?|write)\b/i.test(lower) ||
    /(?:தயாரி|உருவாக்கு|கொடு|செய்து)/.test(raw);

  const wantsFormatMap: Array<[RegExp, ArtifactFormat]> = [
    [/\b(?:docx|word\s+doc(?:ument)?)\b/i, "docx"],
    [/\b(?:xlsx|excel\s+(?:file|sheet|spreadsheet)|spreadsheet)\b/i, "xlsx"],
    [/\b(?:pptx|powerpoint|slide\s+deck)\b/i, "pptx"],
    [/\b(?:csv\s+file|export\s+as\s+csv|generate\s+a?\s*csv)\b/i, "csv"],
    [/\b(?:markdown\s+file|export\s+as\s+(?:md|markdown)|\.md\s+file)\b/i, "md"],
    [/\b(?:text\s+file|\.txt\s+file|export\s+as\s+txt)\b/i, "txt"],
    [/\b(?:json\s+file|\.json\s+file|export\s+as\s+json)\b/i, "json"],
  ];

  let requestedFormat: ArtifactFormat | null = wantsPdfExplicit && !isAnalysisOfUpload ? "pdf" : null;
  if (!requestedFormat && fileActionVerb && !isAnalysisOfUpload) {
    for (const [re, fmt] of wantsFormatMap) {
      if (re.test(lower)) {
        requestedFormat = fmt;
        break;
      }
    }
  }

  // Contextual follow-up like "save that as a downloadable document" or explicit multi-page report generation
  if (!requestedFormat && !isAnalysisOfUpload) {
    const genericDownloadRequest =
      /\b(?:downloadable\s+(?:file|document|report)|generate\s+a\s+file|create\s+a\s+file|make\s+a\s+file)\b/i.test(lower);
    const multiPageDocRequest =
      /\b(?:two|three|four|five|\d+)[- ]page\s+(?:\w+\s+){0,3}(?:report|document|guide|summary|brief|handbook)\b/i.test(lower) ||
      (/\b(?:create|generate|prepare|produce|make)\s+(?:a|an|me\s+a)?\s*(?:\w+\s+){0,4}(?:company\s+report|formal\s+report|printable\s+report|sales\s+report)\b/i.test(lower) && /\b(?:table|page|pages|section|sections)\b/i.test(lower));
    const followUpPdf =
      /\b(?:save|export|turn|convert)\s+(?:it|this|that)\s+(?:into|as|to)\s+(?:a\s+)?(?:pdf|document|file)\b/i.test(lower);
    if (genericDownloadRequest || multiPageDocRequest || followUpPdf) {
      requestedFormat = "pdf";
    }
  }

  if (!requestedFormat && history.length > 0 && /\b(?:download|file|pdf)\b/i.test(lower) && /^(?:yes|ok|sure|please|do it|generate it|create it)/i.test(lower)) {
    requestedFormat = "pdf";
  }

  if (!requestedFormat) {
    return { wantsFile: false, requestedFormat: null, unsupportedFormat: null, toolName: null, wantsTamil: false };
  }

  const wantsTamil = /\btamil\b|தமிழ்/i.test(raw);
  const matchingTool = Object.values(TOOL_REGISTRY).find((t) => t.format === requestedFormat);
  if (matchingTool && matchingTool.enabled) {
    return {
      wantsFile: true,
      requestedFormat,
      unsupportedFormat: null,
      toolName: matchingTool.name,
      wantsTamil,
    };
  }

  return {
    wantsFile: true,
    requestedFormat,
    unsupportedFormat: requestedFormat,
    toolName: matchingTool?.name || null,
    wantsTamil,
  };
}

export function buildToolSystemInstruction(intent: ToolIntentAnalysis): string {
  const enabledNames = Object.values(TOOL_REGISTRY)
    .filter((t) => t.enabled)
    .map((t) => `${t.name} (${t.format.toUpperCase()})`)
    .join(", ");
  const plannedFormats = Object.values(TOOL_REGISTRY)
    .filter((t) => !t.enabled)
    .map((t) => t.format.toUpperCase())
    .join(", ");

  if (intent.unsupportedFormat) {
    return [
      `Registered downloadable file generation tools: ONLY ${enabledNames}.`,
      `Unsupported formats right now: ${plannedFormats} (including requested ${intent.unsupportedFormat.toUpperCase()}).`,
      `Clearly inform the user that ${intent.unsupportedFormat.toUpperCase()} generation is not currently available and offer to generate a PDF using generate_pdf instead if helpful.`,
      "Never claim a file was created, never invent filenames, byte sizes, page counts, or fake download links.",
    ].join(" ");
  }

  if (intent.wantsFile && intent.toolName === "generate_pdf") {
    const parts = [
      "You have access to a server-side PDF generator tool: generate_pdf.",
      "Call generate_pdf with structured JSON arguments (title, filename ending in .pdf, and 2-4 crisp, informative sections using paragraphs, bullets/numbered lists, math blocks, code blocks, or tables).",
      "Keep content clear, direct, and concise (under 300 words total) so tool execution completes quickly.",
      "For multi-page requests (like a two-page report), include 2-3 concise sections and set page_break: true on a later section.",
    ];
    if (intent.wantsTamil) {
      parts.push(
        "CRITICAL BILINGUAL TOKEN BUDGET: Unicode Tamil consumes ~3x more tokens than English. Write EXACTLY 2 short sections with 1 short English paragraph (1-2 sentences) and 1 short Tamil paragraph (1-2 natural Unicode Tamil sentences) plus 2 brief bullet points. Keep total JSON compact so generation finishes rapidly without truncation.",
      );
    } else {
      parts.push("For Tamil and English requests, write authentic Unicode Tamil and English text in the sections.");
    }
    parts.push("NEVER claim you cannot create PDFs and NEVER invent URLs or file statistics.");
    return parts.join(" ");
  }

  return [
    `Document capability: ThinkFrame AI can generate real downloadable PDF files when requested via generate_pdf (${plannedFormats} are not enabled yet).`,
    "Only call generate_pdf when the user asks to create/export a downloadable PDF file.",
  ].join(" ");
}

export function sanitizePdfFilename(raw: unknown, fallbackTitle = "thinkframe-document"): string {
  let candidate = cleanPdfText(raw)
    .replace(/[/\\]/g, "-")
    .replace(/\.\.+/g, "-")
    .replace(/^\.+/, "");
  if (candidate.toLowerCase().endsWith(".pdf")) {
    candidate = candidate.slice(0, -4);
  }
  candidate = candidate
    .replace(/[^a-zA-Z0-9\u0B80-\u0BFF _-]+/g, "-")
    .replace(/[\s_]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");
  if (!candidate) {
    candidate = cleanPdfText(fallbackTitle)
      .replace(/[^a-zA-Z0-9 _-]+/g, "-")
      .replace(/[\s_]+/g, "-")
      .replace(/-+/g, "-")
      .replace(/^-|-$/g, "")
      .toLowerCase();
  }
  if (!candidate) candidate = "thinkframe-document";
  return candidate.slice(0, 72) + ".pdf";
}

function asStringArray(value: unknown, maxItems: number, maxLen: number): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  for (const item of value) {
    if (out.length >= maxItems) break;
    const str = typeof item === "string" ? cleanPdfText(item) : typeof item === "number" ? String(item) : "";
    if (str) out.push(str.slice(0, maxLen));
  }
  return out;
}

export function validateGeneratePdfArgs(rawArgs: unknown): PdfDocumentSpec {
  if (!rawArgs || typeof rawArgs !== "object" || Array.isArray(rawArgs)) {
    throw new ToolValidationError("invalid_tool_args", "Tool arguments must be a structured JSON object.");
  }
  const args = rawArgs as Record<string, unknown>;
  const title = cleanPdfText(args.title || args.document_title || args.name).slice(0, 200);
  if (!title) {
    throw new ToolValidationError("invalid_tool_args", "PDF generation requires a non-empty document title.");
  }
  const subtitle = args.subtitle ? cleanPdfText(args.subtitle).slice(0, 300) : undefined;
  const filename = sanitizePdfFilename(args.filename, title);

  const rawLayout = (args.layout && typeof args.layout === "object" && !Array.isArray(args.layout))
    ? (args.layout as Record<string, unknown>)
    : {};
  const pageSize = String(rawLayout.page_size || rawLayout.pageSize || "A4").toLowerCase() === "letter" ? "Letter" : "A4";
  const orientation = String(rawLayout.orientation || "portrait").toLowerCase() === "landscape" ? "landscape" : "portrait";
  const rawMargin = Number(rawLayout.margin);
  const margin = Number.isFinite(rawMargin) ? Math.max(36, Math.min(84, Math.round(rawMargin))) : 52;

  const layout = {
    pageSize,
    orientation,
    margin,
    headerText: rawLayout.header_text ? cleanPdfText(rawLayout.header_text).slice(0, 100) : undefined,
    footerText: rawLayout.footer_text ? cleanPdfText(rawLayout.footer_text).slice(0, 100) : undefined,
    showPageNumbers: rawLayout.show_page_numbers !== false,
  } as const;

  const rawSections = Array.isArray(args.sections) ? args.sections : [];
  const sections: PdfSectionSpec[] = [];
  let totalChars = title.length + (subtitle?.length || 0);

  for (const item of rawSections.slice(0, 40)) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const s = item as Record<string, unknown>;
    const sec: PdfSectionSpec = {};

    if (typeof s.heading === "string" && cleanPdfText(s.heading)) {
      sec.heading = cleanPdfText(s.heading).slice(0, 200);
      totalChars += sec.heading.length;
    }
    const lvl = Number(s.level);
    sec.level = lvl === 1 || lvl === 3 ? lvl : 2;
    if (s.page_break === true || s.pageBreak === true) {
      sec.pageBreak = true;
    }

    const paragraphs = asStringArray(s.paragraphs ?? (typeof s.content === "string" ? [s.content] : s.body ? [s.body] : []), 30, 8000);
    if (paragraphs.length) {
      sec.paragraphs = paragraphs;
      totalChars += paragraphs.reduce((acc, p) => acc + p.length, 0);
    }

    const bullets = asStringArray(s.bullets ?? s.bullet_points ?? s.list, 50, 1000);
    if (bullets.length) {
      sec.bullets = bullets;
      totalChars += bullets.reduce((acc, p) => acc + p.length, 0);
    }

    const numbered = asStringArray(s.numbered ?? s.numbered_list ?? s.steps, 50, 1000);
    if (numbered.length) {
      sec.numbered = numbered;
      totalChars += numbered.reduce((acc, p) => acc + p.length, 0);
    }

    const rawMath = Array.isArray(s.math ?? s.equations) ? (s.math ?? s.equations) as unknown[] : [];
    const mathList: Array<{ label?: string; expression: string; result?: string }> = [];
    for (const m of rawMath.slice(0, 20)) {
      if (typeof m === "string" && cleanPdfText(m)) {
        mathList.push({ expression: cleanPdfText(m).slice(0, 500) });
      } else if (m && typeof m === "object" && !Array.isArray(m)) {
        const mo = m as Record<string, unknown>;
        const expr = cleanPdfText(mo.expression ?? mo.formula ?? mo.latex).slice(0, 500);
        if (expr) {
          mathList.push({
            label: mo.label ? cleanPdfText(mo.label).slice(0, 120) : undefined,
            expression: expr,
            result: mo.result ? cleanPdfText(mo.result).slice(0, 200) : undefined,
          });
        }
      }
    }
    if (mathList.length) {
      sec.math = mathList;
      totalChars += mathList.reduce((acc, m) => acc + m.expression.length + (m.label?.length || 0), 0);
    }

    if (s.table && typeof s.table === "object" && !Array.isArray(s.table)) {
      const tbl = s.table as Record<string, unknown>;
      const headers = asStringArray(tbl.headers ?? tbl.columns, 12, 160);
      if (headers.length > 0) {
        const rawRows = Array.isArray(tbl.rows) ? tbl.rows : [];
        const rows: string[][] = [];
        for (const r of rawRows.slice(0, 150)) {
          if (!Array.isArray(r)) continue;
          const cells = headers.map((_, ci) => cleanPdfText(r[ci] ?? "").slice(0, 400));
          rows.push(cells);
          totalChars += cells.reduce((acc, c) => acc + c.length, 0);
        }
        sec.table = { headers, rows };
      }
    }

    if (s.code && typeof s.code === "object" && !Array.isArray(s.code)) {
      const c = s.code as Record<string, unknown>;
      const content = cleanPdfText(c.content ?? c.code).slice(0, 12000);
      if (content) {
        sec.code = {
          language: c.language ? cleanPdfText(c.language).slice(0, 32) : undefined,
          content,
        };
        totalChars += content.length;
      }
    }

    const hasBody = Boolean(
      sec.heading || sec.paragraphs?.length || sec.bullets?.length ||
      sec.numbered?.length || sec.math?.length || sec.table || sec.code,
    );
    if (hasBody) sections.push(sec);
  }

  // Fallback if caller passed top-level paragraphs/content without nesting under sections.
  if (sections.length === 0) {
    const topParagraphs = asStringArray(args.paragraphs ?? (typeof args.content === "string" ? [args.content] : []), 20, 8000);
    if (topParagraphs.length) {
      sections.push({ paragraphs: topParagraphs });
      totalChars += topParagraphs.reduce((acc, p) => acc + p.length, 0);
    }
  }

  if (sections.length === 0) {
    throw new ToolValidationError("invalid_tool_args", "PDF generation requires at least one content section.");
  }
  if (totalChars > 120_000) {
    throw new ToolValidationError("content_too_large", "PDF document text exceeds the 120,000 character safety limit.");
  }

  return { title, subtitle, filename, layout, sections };
}

export function extractToolCallsFromModelOutput(
  nativeToolCalls: Array<Record<string, unknown>>,
  rawContent: string,
): ToolCallRequest[] {
  const parsed: ToolCallRequest[] = [];

  for (const call of nativeToolCalls) {
    const fn = (call.function && typeof call.function === "object")
      ? (call.function as Record<string, unknown>)
      : call;
    const name = typeof fn.name === "string" ? fn.name.trim() : "";
    let args: unknown = fn.arguments;
    if (typeof args === "string") {
      try {
        args = JSON.parse(args);
      } catch {
        continue;
      }
    }
    if (name && args && typeof args === "object" && !Array.isArray(args)) {
      parsed.push({
        id: typeof call.id === "string" ? call.id : undefined,
        name,
        arguments: args as Record<string, unknown>,
      });
    }
  }

  if (parsed.length > 0) return parsed;

  // Fallback 1: <tool_call>{...}</tool_call> XML tags emitted inside content.
  const xmlMatches = [...rawContent.matchAll(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi)];
  for (const m of xmlMatches) {
    try {
      const obj = JSON.parse(m[1]);
      const name = typeof obj?.name === "string" ? obj.name.trim() : "";
      const args = obj?.arguments;
      if (name && args && typeof args === "object" && !Array.isArray(args)) {
        parsed.push({ name, arguments: args as Record<string, unknown> });
      }
    } catch {
      // Ignore malformed tag block.
    }
  }
  if (parsed.length > 0) return parsed;

  // Fallback 2: fenced or raw JSON object matching tool envelope or generate_pdf schema directly.
  const jsonCandidate = rawContent.match(/```(?:json)?\s*([\s\S]*?)```/i)?.[1]?.trim() || rawContent.trim();
  if (jsonCandidate.startsWith("{") && jsonCandidate.endsWith("}")) {
    try {
      const obj = JSON.parse(jsonCandidate) as Record<string, unknown>;
      if (typeof obj.name === "string" && obj.arguments && typeof obj.arguments === "object" && !Array.isArray(obj.arguments)) {
        parsed.push({ name: obj.name.trim(), arguments: obj.arguments as Record<string, unknown> });
      } else if (typeof obj.title === "string" && Array.isArray(obj.sections)) {
        parsed.push({ name: "generate_pdf", arguments: obj });
      }
    } catch {
      // Not valid JSON fallback.
    }
  }

  return parsed;
}

export async function executeRegisteredTool(
  call: ToolCallRequest,
  deps: PdfDependencies = {},
  options: { requestedMinPages?: number } = {},
): Promise<{
  tool: RegisteredTool;
  spec: PdfDocumentSpec;
  bytes: Uint8Array;
  pageCount: number;
  sha256: string;
  sizeBytes: number;
  renderMs: number;
}> {
  const tool = TOOL_REGISTRY[call.name];
  if (!tool) {
    throw new ToolValidationError("unknown_tool", `Requested tool "${call.name}" is not registered.`);
  }
  if (!tool.enabled) {
    throw new ToolValidationError("unsupported_format", `${tool.format.toUpperCase()} generation (${tool.name}) is not currently enabled.`);
  }
  if (tool.name !== "generate_pdf") {
    throw new ToolValidationError("unsupported_tool", `Tool "${tool.name}" is not implemented.`);
  }

  const spec = validateGeneratePdfArgs(call.arguments);
  let rendered = await generatePdfDocument(spec, deps);

  // If the user explicitly requested a multi-page layout (e.g. "two-page") and the generated PDF
  // happened to fit on fewer pages without an explicit break, insert a balanced section page break.
  const targetPages = Math.min(4, Math.max(1, options.requestedMinPages || 1));
  if (rendered.pageCount < targetPages && spec.sections.length >= 2) {
    const neededBreaks = targetPages - rendered.pageCount;
    const step = Math.max(1, Math.floor(spec.sections.length / (neededBreaks + 1)));
    let breaksAdded = 0;
    for (let idx = step; idx < spec.sections.length && breaksAdded < neededBreaks; idx += step) {
      spec.sections[idx].pageBreak = true;
      breaksAdded++;
    }
    if (breaksAdded === 0 && spec.sections.length > 1) {
      spec.sections[Math.floor(spec.sections.length / 2)].pageBreak = true;
    }
    rendered = await generatePdfDocument(spec, deps);
  }

  return {
    tool,
    spec,
    ...rendered,
  };
}
