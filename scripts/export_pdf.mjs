import PDFDocument from "pdfkit";
import fs from "node:fs";

let input = "";
for await (const chunk of process.stdin) input += chunk;
const payload = JSON.parse(input || "{}");
const title = String(payload.title || "Artifact");
const content = String(payload.content || "");
const outPath = process.argv[2];

const doc = new PDFDocument({ margin: 48, size: "A4" });
const stream = fs.createWriteStream(outPath);
doc.pipe(stream);

if (title) {
  doc.font("Helvetica-Bold").fontSize(18).fillColor("#111111").text(title, { paragraphGap: 10 });
}

let inCode = false;
const codeBuf = [];
const flushCode = () => {
  if (!codeBuf.length) return;
  doc.moveDown(0.2);
  doc.font("Courier").fontSize(9.5).fillColor("#222222").text(codeBuf.join("\n"), {
    indent: 10,
    paragraphGap: 6,
  });
  codeBuf.length = 0;
};

for (const rawLine of content.replace(/\r\n/g, "\n").split("\n")) {
  if (/^\s*(`{3,}|~{3,})/.test(rawLine)) {
    if (inCode) {
      flushCode();
      inCode = false;
    } else {
      inCode = true;
    }
    continue;
  }
  if (inCode) {
    codeBuf.push(rawLine);
    continue;
  }
  const hm = rawLine.match(/^(#{1,4})\s+(.+)$/);
  if (hm) {
    const level = hm[1].length;
    const size = level === 1 ? 15 : level === 2 ? 13 : 11.5;
    doc.moveDown(0.35);
    doc.font("Helvetica-Bold").fontSize(size).fillColor("#111111")
      .text(hm[2].replace(/\*\*/g, "").trim(), { paragraphGap: 4 });
  } else if (/^\s*[-*]\s+/.test(rawLine)) {
    doc.font("Helvetica").fontSize(10.5).fillColor("#222222")
      .text("• " + rawLine.replace(/^\s*[-*]\s+/, "").replace(/\*\*/g, ""), { indent: 12, paragraphGap: 2 });
  } else if (rawLine.trim()) {
    doc.font("Helvetica").fontSize(10.5).fillColor("#222222")
      .text(rawLine.replace(/\*\*/g, ""), { paragraphGap: 4 });
  } else {
    doc.moveDown(0.25);
  }
}
if (inCode) flushCode();

doc.end();
await new Promise((resolve, reject) => {
  stream.on("finish", resolve);
  stream.on("error", reject);
});
