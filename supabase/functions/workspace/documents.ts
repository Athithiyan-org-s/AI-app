const TEXT_EXTENSIONS = new Set([
  ".txt", ".csv", ".json", ".md", ".py", ".js", ".ts",
  ".html", ".css", ".sql", ".java", ".cpp", ".c", ".rs", ".go",
]);

function getExtension(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot).toLowerCase() : "";
}

function decodeXmlEntities(input: string): string {
  return input
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, "\"")
    .replace(/&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number.parseInt(n, 10)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, n) => String.fromCodePoint(Number.parseInt(n, 16)));
}

export async function extractDocumentText(name: string, bytes: Uint8Array): Promise<string> {
  if (bytes.byteLength === 0 || bytes.byteLength > 5_242_880) {
    throw new Error("Document must be between 1 byte and 5 MiB.");
  }

  const ext = getExtension(name);
  let text = "";

  if (TEXT_EXTENSIONS.has(ext)) {
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
    if (ext === ".json") JSON.parse(text);
  } else if (ext === ".docx") {
    const { default: JSZip } = await import("npm:jszip@3.10.1");
    const zip = await JSZip.loadAsync(bytes);
    const entries = Object.values(zip.files);
    if (entries.length > 2048) throw new Error("Expanded document has too many entries.");
    const docFile = zip.file("word/document.xml");
    if (!docFile) throw new Error("Invalid DOCX archive.");
    const xml = await docFile.async("string");
    if (xml.length > 16_000_000) throw new Error("Expanded document too large.");
    text = decodeXmlEntities(
      xml
        .replace(/<\/w:p>/g, "\n")
        .replace(/<w:tab\/>/g, "\t")
        .replace(/<w:br[^>]*\/>/g, "\n")
        .replace(/<[^>]+>/g, ""),
    );
  } else if (ext === ".pdf") {
    const header = new TextDecoder("ascii").decode(bytes.subarray(0, 5));
    if (header !== "%PDF-") throw new Error("Invalid PDF file.");
    const { extractText } = await import("npm:unpdf@0.12.1");
    const result = await extractText(bytes, { mergePages: true });
    text = typeof result?.text === "string" ? result.text : Array.isArray(result?.text) ? result.text.join("\n") : "";
  } else {
    throw new Error("Unsupported document format.");
  }

  if (!text.trim() || text.includes("\x00") || text.length > 250_000) {
    throw new Error("Extracted document text is empty, binary, or exceeds 250,000 characters.");
  }
  return text;
}

export function chunkDocumentText(text: string): string[] {
  const chunks: string[] = [];
  for (let i = 0; i < text.length; i += 1200) {
    const chunk = text.slice(i, i + 1350);
    if (chunk.trim()) chunks.push(chunk);
    if (chunks.length >= 256) break;
  }
  if (!chunks.length) throw new Error("Document produced no text chunks.");
  return chunks;
}
