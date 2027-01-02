import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const app = readFileSync(new URL("../web/app.js",import.meta.url),"utf8");
function element() {
  return {
    children:[], dataset:{}, textContent:"", classList:{add(){},toggle(){}},
    setAttribute(key,value){ this[key]=value; },
    append(...nodes){ this.children.push(...nodes); },
    replaceChildren(){ this.children=[]; },
    addEventListener(event,handler){ this[event]=handler; },
    remove(){ this.removed=true; }
  };
}
function panel(initial) {
  const factory = runInNewContext(app.slice(app.indexOf("function createThinkingPanel("),
    app.indexOf("function syncWelcomeState(")) + "\ncreateThinkingPanel", {
    document:{createElement:element}, makeSvgIcon:element, transcript:null,
    activeThinkingTimers:new Set(),setTimeout:()=>1,clearTimeout:()=>{}
  });
  return factory(initial);
}
test("greeting starts with one quiet noninteractive indicator and no history disclosure",()=>{
  const p=panel();
  const button=p.element.children[0];
  assert.equal(button.disabled,true);
  assert.equal(button.children[1].textContent,"Preparing response\u2026");
  p.update({phase:"streaming"});
  assert.equal(p.element.hidden,true);
  p.complete();
  p.update({phase:"reasoning",reasoning_active:true});
  assert.equal(p.element.dataset.state,"completed");
});
test("only genuine operational activity expands and survives completion",()=>{
  const p=panel();
  const [button,body]=p.element.children;
  p.update({phase:"reasoning", reasoning_active:true, thinking_summary:[
    {title:"Reasoning model active",detail:"private text"},{title:"private text"}]});
  assert.equal(button.disabled,false);
  button.click();
  assert.equal(body.hidden,false);
  assert.equal(body.children[0].children.length,1);
  assert.equal(body.children[0].children[0].children.length,1);
  p.update({phase:"streaming"});
  p.complete({measured:true,thoughtDurationS:3});
  assert.equal(button.children[1].textContent,"Thought for 3 seconds");
  assert.equal(button["aria-expanded"],"true");
  button.click();
  assert.equal(body.hidden,true);
});
test("historical preparation time cannot be labeled reasoning",()=>{
  const p=panel({completed:true,thoughtDurationS:99,thinkingSummary:[{title:"Reviewing documents"}]});
  assert.equal(p.element.hidden,true);
});


test("operational states stay labeled without claiming reasoning",()=>{
  const p=panel();
  const [button,body]=p.element.children;
  p.update({phase:"searching",thinking_summary:[{title:"Searching the web"}]});
  p.update({phase:"preparing",thinking_summary:[{title:"Searching the web",detail:"0 web results"}]});
  p.update({phase:"validating"});
  assert.equal(button.children[1].textContent,"Finalizing response\u2026");
  assert.equal(button.disabled,true);
  assert.equal(body.hidden,true);
  p.update({phase:"streaming"});
  assert.equal(p.element.hidden,true);
});

test("reattaching removes stale continuation notice and actions without clearing text", () => {
  const start = app.indexOf("function clearPreviousOutcome(");
  const clear = runInNewContext("(" + app.slice(start, app.indexOf("\n}", start)+2) + ")");
  const removed = [];
  clear({querySelector(selector) {
    return {remove(){removed.push(selector)}, replaceChildren(){removed.push(selector)}};
  }});
  assert.deepEqual(removed, [".msg-actions", ".msg-incomplete-note", ".msg-inline-error"]);
  assert.match(app, /article\.dataset\.generationId = requestId;\s*const text = [^;]+;\s*clearPreviousOutcome\(article\)/);
});


test("reply replay isolates ownership and ignores duplicate UTF-8 frames", async () => {
  const start = app.indexOf("async function readStream(");
  const read = runInNewContext("(" + app.slice(start, app.indexOf("\n}", start)+2) + ")", { TextDecoder, setTimeout, clearTimeout });
  const owner = {chatId:"chat",requestId:"run",targetId:7};
  const stream = values => {
    const raw = new TextEncoder().encode(values.map(event=>JSON.stringify({
      request_id:"run",chat_id:"chat",target_message_id:7,...event
    })).join("\n"));
    return new Response(new ReadableStream({start(controller){
      for (const byte of raw) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    }}));
  };
  const first = {type:"delta",text:"தமிழ்",sequence:0};
  const invoke = (events,write) => read(stream(events),write,()=>{},null,null,null,null,null,owner);
  let text = "";
  assert.equal(await invoke([first,first,{type:"done",sequence:1}],d=>{text+=d}),true);
  assert.equal(text,"தமிழ்");
  await assert.rejects(invoke([{...first,target_message_id:8}],()=>{}),/target changed/);
  await assert.rejects(invoke([{...first,sequence:2}],()=>{}),/Missing response event/);
});

test("validated sections can resume progress without losing the open disclosure", () => {
  const p=panel();
  const [button,body]=p.element.children;
  const label=button.children[1];
  const summary=[{title:"Processing multiple questions",detail:"Question 2"}];
  p.update({phase:"streaming"});
  p.update({phase:"sections",thinking_summary:summary});
  assert.equal(p.element.hidden,false);
  assert.equal(label.textContent,"Processing question 2…");
  assert.equal(button.disabled,true);
  p.update({phase:"reasoning",reasoning_active:true,
    thinking_summary:[...summary,{title:"Reasoning model active"}]});
  button.click();
  assert.equal(label.textContent,"Thinking…");
  p.update({phase:"validating"});
  assert.equal(body.hidden,false);
  assert.equal(label.textContent,"Validating results…");
  p.update({phase:"streaming"});
  p.complete({measured:true,thoughtDurationS:4});
  p.update({phase:"recovering"});
  assert.equal(label.textContent,"Thought for 4 seconds");
  assert.equal(body.hidden,false);
});

test("Image generation exposes one genuine waiting phase and finishes on first answer",()=>{
  const p=panel();
  p.update({phase:"creating_image"});
  assert.equal(p.element.dataset.state,"creating_image");
  p.update({phase:"streaming"});
  assert.equal(p.element.hidden,true);
});
