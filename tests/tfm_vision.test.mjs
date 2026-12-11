import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import { build } from "esbuild";

const compile = async name => {
  const bundle = await build({entryPoints:["supabase/functions/workspace/" + name + ".ts"],bundle:true,write:false,format:"esm",platform:"node"});
  return import("data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].text).toString("base64"));
};
const vision = await compile("vision");
const ollama = await compile("ollama");
const router = await compile("router");
const USER = "11111111-1111-4111-8111-111111111111";
const CHAT = "22222222-2222-4222-8222-222222222222";
const ID = "33333333-3333-4333-8333-333333333333";
const OTHER = "44444444-4444-4444-8444-444444444444";
const jpeg = Buffer.from("/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAAMABADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDiKKKK+aP10//Z", "base64");
function dbFixture({owner=USER, chat=CHAT, linked=true, bytes=jpeg, reportedBytes=bytes.length, storageError=false}={}) {
  const seen = {downloads:0, filters:[]};
  const rows = {attachments:{id:ID,owner_id:owner,conversation_id:chat,bytes:reportedBytes},conversation_attachments:linked?{attachment_id:ID,conversation_id:CHAT}:null};
  return {seen, db:{from(table){const filters=[]; return {select(){return this},eq(k,v){filters.push([k,v]);seen.filters.push([table,k,v]);return this},async maybeSingle(){const row=rows[table];return {data:row&&filters.every(([k,v])=>row[k]===v)?row:null,error:null}}}},storage:{from(bucket){assert.equal(bucket,"workspace-files");return {async download(path){seen.downloads++;assert.equal(path,USER+"/"+ID);return {data:storageError?null:new Blob([bytes],{type:"image/jpeg"}),error:storageError?Error("missing"):null}}}}}}};
}

test("image reference round trip and reserved input rejection",()=>{
  const text=vision.appendImageRef("Read the sign",ID);
  assert.equal(vision.imageRef(text),ID);assert.equal(vision.stripImageRef(text),"Read the sign");
  assert.equal(vision.imageRef("Read the sign"),null);
  assert.throws(()=>vision.appendImageRef(text,ID));assert.throws(()=>vision.appendImageRef("Read","../other"));
});
test("JPEG size, signature, and dimension guards",()=>{
  assert.doesNotThrow(()=>vision.validateVisionJpeg(jpeg));
  assert.throws(()=>vision.validateVisionJpeg(new Uint8Array(1048577)),e=>e.code==="invalid_image");
  assert.throws(()=>vision.validateVisionJpeg(Buffer.from("<svg>bad</svg>")),e=>e.code==="invalid_image");
  const big=Buffer.from(jpeg);const sof=big.indexOf(Buffer.from([255,192]));assert.ok(sof>0);big.writeUInt16BE(2048,sof+7);
  assert.throws(()=>vision.validateVisionJpeg(big),e=>e.code==="invalid_image");
});
test("authenticated owner and current-conversation image is fetched",async()=>{
  const f=dbFixture();const image=await vision.loadVisionAttachment(f.db,USER,CHAT,ID,"read");
  assert.deepEqual(Buffer.from(image.base64,"base64"),jpeg);assert.equal(image.question,"read");assert.equal(f.seen.downloads,1);
  assert.ok(f.seen.filters.some(x=>x.join(":")==="attachments:owner_id:"+USER));
  assert.ok(f.seen.filters.some(x=>x.join(":")==="attachments:conversation_id:"+CHAT));
});
test("foreign account, foreign chat, missing link and malformed ID fail before storage",async()=>{
  for(const opts of [{owner:OTHER},{chat:OTHER},{linked:false}]){
    const f=dbFixture(opts);await assert.rejects(vision.loadVisionAttachment(f.db,USER,CHAT,ID,"read"),e=>e.code==="image_unavailable");assert.equal(f.seen.downloads,0);
  }
  const f=dbFixture();await assert.rejects(vision.loadVisionAttachment(f.db,USER,CHAT,"../other","read"));assert.equal(f.seen.downloads,0);
});
test("missing and oversized storage contents fail closed",async()=>{
  for(const opts of [{storageError:true},{reportedBytes:1048577},{reportedBytes:jpeg.length+1},{bytes:Buffer.from("not an image")}]){
    const f=dbFixture(opts);await assert.rejects(vision.loadVisionAttachment(f.db,USER,CHAT,ID,"read"));
  }
});
test("actual reasoning classifier and TFM routing choose correct engine",()=>{
  for(const [q,hasImage,expected] of [["Hello",false,"tfm-8b:latest"],["Extract all visible text.",true,"qwen3-vl:4b-instruct"],["Identify the shapes and colors.",true,"qwen3-vl:4b-instruct"],["Analyze the image and solve the equation.",true,"qwen3-vl:8b-thinking"]]){
    const route=router.routeReasoning({message:q,hasAttachment:hasImage});assert.equal(ollama.selectTFMEngine(q,hasImage,route.mode),expected);
  }
});
test("authorized image bytes reach actual Ollama stream transport",async()=>{
  const f=dbFixture();const image=await vision.loadVisionAttachment(f.db,USER,CHAT,ID,"read");const oldFetch=globalThis.fetch;
  const cfg={configured:true,baseUrl:"http://127.0.0.1:11434",password:"",numCtx:2048,numGpu:15,numBatch:128,keepAlive:-1,maxExecutionMs:132000,coldStartTimeoutMs:10000,streamIdleTimeoutMs:10000};
  try {
    for(const model of vision.VISION_MODELS){let body;globalThis.fetch=async(url,init)=>{assert.equal(url,cfg.baseUrl+"/api/chat");body=JSON.parse(init.body);return new Response(JSON.stringify({message:{content:"OK"},done:true})+"\n")};
      const result=await ollama.streamOllamaChat(cfg,{model,messages:[{role:"user",content:image.question,images:[image.base64]}],mode:model.endsWith("thinking")?"deep":"fast"},{onDelta(){}},new AbortController().signal);
      assert.equal(result.content,"OK");assert.equal(body.model,model);assert.deepEqual(body.messages[0].images,[image.base64]);assert.equal(body.options.num_ctx,4096);
      if(model.endsWith("instruct"))assert.equal("think" in body,false);else assert.equal(body.think,true);
    }
  }finally{globalThis.fetch=oldFetch}
});
test("browser upload adapter writes JPEG privately; text upload stays text",async()=>{
  const source=readFileSync("cloud/client.js","utf8");const start=source.indexOf("async function registerChatUpload(");const end=source.indexOf("window.workspaceFetch=",start);assert.ok(start>=0&&end>start);
  const calls=[];const db={from(table){return {insert(row){calls.push([table,row]);if(table==="attachments")return {select(){return {async single(){return {data:{id:ID}}}}}};return Promise.resolve({data:{}})},delete(){return {eq(){return Promise.resolve({})}}}}},storage:{from(bucket){return {async upload(path,blob,opts){calls.push([bucket,path,blob,opts]);return {data:{}}},async remove(){return {data:{}}}}}}};
  const ctx=vm.createContext({db,uid:USER,Blob,atob,Uint8Array,Math,Error,unwrap:r=>{if(r.error)throw r.error;return r.data}});
  vm.runInContext(source.slice(start,end)+"\nglobalThis.upload=registerChatUpload;",ctx);
  assert.equal(await ctx.upload(CHAT,{kind:"image",name:"photo.jpg",base64:jpeg.toString("base64")}),ID);
  const stored=calls.find(x=>x[0]==="workspace-files");assert.equal(stored[1],USER+"/"+ID);assert.equal(stored[3].contentType,"image/jpeg");assert.deepEqual(Buffer.from(await stored[2].arrayBuffer()),jpeg);
  calls.length=0;await ctx.upload(CHAT,{name:"notes.txt",text:"Hello"});const text=calls.find(x=>x[0]==="workspace-files");assert.equal(text[3].contentType,"text/plain;charset=utf-8");assert.equal(await text[2].text(),"Hello");
});
test("Edge and client use an attachment ID rather than base64 in persistent message",()=>{
  const edge=readFileSync("supabase/functions/workspace/index.ts","utf8");const client=readFileSync("cloud/client.js","utf8");const html=readFileSync("web/index.html","utf8");
  assert.match(client,/b\.image_attachment_id=uploadId/);assert.match(client,/delete b\.uploaded_file/);assert.match(edge,/loadVisionAttachment\(db, user\.id, conversation, id, visionQuestion\)/);assert.match(edge,/prompt = appendImageRef\(prompt!, vision\.id\)/);assert.match(edge,/promptMessages\[i\]\.images = \[options\.vision\.base64\]/);assert.match(edge,/selected_model: selectedModel/);assert.match(html,/image\/png,image\/jpeg,image\/webp/);
});
