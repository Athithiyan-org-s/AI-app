"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const source = fs.readFileSync(require.resolve("../web/app.js"), "utf8");
const html = fs.readFileSync(require.resolve("../web/index.html"), "utf8");
function extract(start, end) {
  const a = source.indexOf(start), b = source.indexOf(end, a);
  assert.ok(a >= 0 && b > a, "Expected function boundaries");
  return source.slice(a, b);
}
test("elapsed timer updates do not repeat live announcements", () => {
  let writes = 0, announcement = "";
  const live = {get textContent(){return announcement}, set textContent(v){writes++;announcement=v}};
  const visible = {textContent:"", classList:{toggle(){}}};
  const ctx = vm.createContext({$:id=>id==="status"?visible:live});
  vm.runInContext(extract("function status(", "async function api("), ctx);
  vm.runInContext('status("Working · 1s",false,"Working"); status("Working · 2s",false,"Working");', ctx);
  assert.equal(writes,1);
  assert.equal(visible.textContent,"Working · 2s");
  vm.runInContext('status("Completed");',ctx);
  assert.equal(writes,2);
  assert.match(html,/id="status-announcement"[^>]*role="status"/);
});
test("sidebar state follows mobile drawer and desktop collapse", () => {
  let mobile = true, open = false, collapsed = false, expanded, focused = false;
  const sidebar = {classList:{contains:()=>open,toggle:(_,v)=>open=v},contains:()=>false,inert:false};
  const main = {inert:false}, shell={classList:{contains:()=>collapsed}}, backdrop={hidden:false};
  const toggle={setAttribute:(k,v)=>{assert.equal(k,"aria-expanded");expanded=v},focus:()=>focused=true};
  const ctx = vm.createContext({$:id=>({"sidebar":sidebar,"open-sidebar":toggle,"backdrop":backdrop}[id]),matchMedia:()=>({matches:mobile}),document:{querySelector:s=>s==="main"?main:shell,activeElement:null}});
  vm.runInContext(extract("function syncSidebar(", "function applyTheme("),ctx);
  vm.runInContext("syncSidebar()",ctx);
  assert.equal(sidebar.inert,true); assert.equal(main.inert,false); assert.equal(expanded,"false");
  vm.runInContext("setSidebar(true)",ctx);
  assert.equal(sidebar.inert,false); assert.equal(main.inert,true); assert.equal(backdrop.hidden,false); assert.equal(expanded,"true");
  mobile=false; open=false;
  vm.runInContext("syncSidebar()",ctx);
  assert.equal(main.inert,false); assert.equal(backdrop.hidden,true); assert.equal(expanded,"true");
  collapsed=true;sidebar.contains=()=>true;
  vm.runInContext("syncSidebar()",ctx);
  assert.equal(sidebar.inert,true);assert.equal(expanded,"false");assert.equal(focused,true);
});
test("composer follows wrapped content and caps height", () => {
  const input={style:{},scrollHeight:96};
  const ctx=vm.createContext({input});
  vm.runInContext(extract("function resizeInput(", 'input.addEventListener("input", resizeInput)'),ctx);
  vm.runInContext("resizeInput()",ctx);
  assert.equal(input.style.height,"96px");
  input.scrollHeight=400;vm.runInContext("resizeInput()",ctx);
  assert.equal(input.style.height,"180px");
  input.scrollHeight=22;vm.runInContext("resizeInput()",ctx);
  assert.equal(input.style.height,"46px");
});
