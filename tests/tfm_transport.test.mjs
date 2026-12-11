import { test } from "node:test";
import assert from "node:assert/strict";
import { build } from "esbuild";

const compiled = await build({
  entryPoints: ["supabase/functions/workspace/ollama.ts"],
  bundle: true, write: false, format: "esm", platform: "node",
});
const api = await import("data:text/javascript;base64," + Buffer.from(compiled.outputFiles[0].text).toString("base64"));

test("TFM routing policy", () => {
  assert.equal(api.selectTFMEngine("Hello", false, "fast"), "tfm-8b:latest");
  assert.equal(api.selectTFMEngine("Extract visible text", true, "standard"), "qwen3-vl:4b-instruct");
  assert.equal(api.selectTFMEngine("Solve the equation", true, "standard"), "qwen3-vl:8b-thinking");
});

test("TFM transport preserves image array and model-compatible options", async () => {
  const oldFetch = globalThis.fetch;
  const cfg = { configured:true, baseUrl:"http://127.0.0.1:11434", password:"", numCtx:2048, numGpu:15, numBatch:128, keepAlive:-1, maxExecutionMs:132000, coldStartTimeoutMs:10000, streamIdleTimeoutMs:10000 };
  try {
    for (const model of ["tfm-8b:latest", "qwen3-vl:4b-instruct", "qwen3-vl:8b-thinking"]) {
      const vision = model.startsWith("qwen3-vl");
      const message = {role:"user", content:"Test", ...(vision ? {images:["dGVzdA=="]} : {})};
      let body;
      globalThis.fetch = async (_url, init) => {
        body = JSON.parse(init.body);
        return new Response(JSON.stringify({message:{content:"OK"},done:true}) + "\n");
      };
      const result = await api.streamOllamaChat(cfg, {model, messages:[message], mode:"standard", think:true}, {onDelta(){}}, new AbortController().signal);
      assert.equal(result.content, "OK");
      assert.equal(body.model, model);
      assert.deepEqual(body.messages, [message]);
      if (model === "qwen3-vl:4b-instruct") assert.equal("think" in body, false);
      else assert.equal(body.think, true);
      assert.equal(body.options.num_ctx, vision ? 4096 : 2048);
      assert.equal("num_gpu" in body.options, !vision);
      assert.equal(body.keep_alive, vision ? 900 : -1);
    }
  } finally { globalThis.fetch = oldFetch; }
});

