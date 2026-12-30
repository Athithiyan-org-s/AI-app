const fs = require("fs");
const path = require("path");
const PDFDocument = require("pdfkit");

const benchDir = path.join(__dirname);
const data = JSON.parse(fs.readFileSync(path.join(benchDir, "ThinkFrame_Benchmark_Results.json"), "utf8"));
const base = data.baseline;
const opt = data.optimized;

const doc = new PDFDocument({ margin: 48 });
const outPath = path.join(benchDir, "ThinkFrame_Benchmark_Report.pdf");
doc.pipe(fs.createWriteStream(outPath));

doc.fontSize(20).text("ThinkFrame AI V3 — TF-BENCH-1.0 Report", { align: "left" });
doc.moveDown(0.5);
doc.fontSize(11).text(`Hardware: ${opt.hardware.gpu_name} (${opt.hardware.gpu_vram_total_mb} MB VRAM) | Commit: ${opt.git_commit}`);
doc.text(`Baseline TF-BENCH-1.0: ${base.tf_bench.total_score} / 100 (${base.tf_bench.passed_count}/30 passed)`);
doc.text(`Optimized TF-BENCH-1.0: ${opt.tf_bench.total_score} / 100 (${opt.tf_bench.passed_count}/30 passed)`);
doc.text(`Autonomous Capability: ${base.autonomous_bench.total_score} -> ${opt.autonomous_bench.total_score} / 100`);
doc.text(`Avg Speed: ${opt.tf_bench.avg_gen_tps} tok/s | Avg TTFT: ${opt.tf_bench.avg_ttft_ms} ms | Avg Latency: ${opt.tf_bench.avg_latency_ms} ms`);
doc.moveDown(1);

doc.fontSize(14).text("Individual Test Summary (Optimized)");
doc.moveDown(0.4);
doc.fontSize(9.5);
for (const r of opt.tf_bench.results) {
  doc.text(`${r.id} | ${r.name} | ${r.passed ? "PASS" : "FAIL"} | ${r.score}/${r.weight} | ${r.elapsed_ms} ms`);
}
doc.end();
console.log("Generated", outPath);
