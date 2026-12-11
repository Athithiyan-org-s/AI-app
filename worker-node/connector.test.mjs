import test from 'node:test';
import assert from 'node:assert/strict';
import {Connector,MODELS,plan,localOrigin,imageToBase64} from './connector.mts';
const png=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/lYkAAAAASUVORK5CYII=','base64');
const image=imageToBase64(png);
const json=x=>Response.json(x);
const lines=(...events)=>new Response(events.map(e=>JSON.stringify(e)+'\n').join(''),{headers:{'content-type':'application/x-ndjson'}});
const done=(model)=>({model,done:true,done_reason:'stop',load_duration:118000000000,total_duration:119000000000,eval_count:3,eval_duration:500000000});
const fake=(chat)=>async(url,opts)=>{
 if(url.endsWith('/api/show'))return json({capabilities:['completion','vision','thinking']});
 if(url.endsWith('/api/chat'))return chat(JSON.parse(opts.body),opts.signal);
 throw Error('Unexpected request');
};
test('automatic routing matches project models',()=>{
 assert.equal(plan({question:'Hello'}).model,MODELS.text);
 assert.equal(plan({question:'Extract all visible text.',image}).model,MODELS.fastVision);
 assert.equal(plan({question:'Analyze the image and solve the equation.',image}).model,MODELS.deepVision);
});
test('loopback only, redirects refused, invalid image rejected',()=>{
 assert.equal(localOrigin('http://127.0.0.1:11434'),'http://127.0.0.1:11434');
 assert.throws(()=>localOrigin('https://example.com'));
 assert.throws(()=>localOrigin('http://127.0.0.1:11434/path'));
 assert.throws(()=>imageToBase64(Buffer.from('not an image')));
});
test('4B vision omits think and uses correct context and 15m retention',async()=>{
 const c=new Connector({fetcher:fake(body=>{
  assert.equal(body.model,MODELS.fastVision);assert.equal(body.think,undefined);
  assert.equal(body.keep_alive,900);assert.equal(body.options.num_ctx,4096);assert.equal(body.options.num_gpu,undefined);
  assert.deepEqual(body.messages.at(-1).images,[image]);
  return lines({message:{content:'Test text'},done:false},done(body.model));
 })});
 const r=await c.generate({question:'Extract all visible text.',image});assert.equal(r.answer,'Test text');
});
test('deep vision supports long cold start and does not forward reasoning',async()=>{
 let deltas='';
 const c=new Connector({fetcher:fake(async body=>{
  assert.equal(body.think,true);assert.equal(body.model,MODELS.deepVision);
  await new Promise(r=>setTimeout(r,30));
  return lines({message:{thinking:'private'}},{message:{content:'6'}},{message:{content:'0'}},done(body.model));
 })});
 const r=await c.generate({question:'Analyze this image and solve the equation.',image,onDelta:d=>{deltas+=d}});
 assert.equal(r.answer,'60');assert.equal(deltas,'60');assert.equal(r.timing.loadSeconds,118);assert.equal(r.timing.tokensPerSecond,6);
});
test('partial stream never treated as complete',async()=>{
 const c=new Connector({fetcher:fake(()=>lines({message:{content:'partial'}}))});
 await assert.rejects(c.generate({question:'Hello'}),e=>e.code==='stream_interrupted'&&e.partial==='partial');
});
test('token cap is reported and empty final rejected',async()=>{
 const a=new Connector({fetcher:fake(body=>lines({message:{content:'partial'}},{...done(body.model),done_reason:'length'}))});
 assert.equal((await a.generate({question:'Hello'})).truncated,true);
 const b=new Connector({fetcher:fake(body=>lines(done(body.model)))});
 await assert.rejects(b.generate({question:'Hello'}),e=>e.code==='empty_answer');
});
test('cancellation propagates to the active fetch',async()=>{
 const ctl=new AbortController();
 const c=new Connector({fetcher:fake((_body,signal)=>new Promise((_,reject)=>{signal.addEventListener('abort',()=>reject(signal.reason),{once:true});}))});
 const p=c.generate({question:'Hello',signal:ctl.signal});setTimeout(()=>ctl.abort(),20);
 await assert.rejects(p,e=>e.code==='cancelled');
});
test('local total deadline works and never reports success',async()=>{
 const c=new Connector({maxMs:20,fetcher:fake((_body,signal)=>new Promise((_,reject)=>{signal.addEventListener('abort',()=>reject(signal.reason),{once:true});}))});
 const keep=setTimeout(()=>{},100);try{await assert.rejects(c.generate({question:'Hello'}),e=>e.code==='timeout');}finally{clearTimeout(keep);}
});
test('multiple generation requests execute serially',async()=>{
 let active=0,maxActive=0;
 const c=new Connector({fetcher:fake(async body=>{active++;maxActive=Math.max(maxActive,active);await new Promise(r=>setTimeout(r,15));active--;return lines({message:{content:'ok'}},done(body.model));})});
 await Promise.all([c.generate({question:'Hello'}),c.generate({question:'Hi'})]);assert.equal(maxActive,1);
});
test('embedding checks dimensions, finite values and releases model',async()=>{
 const c=new Connector({fetcher:async(url,opts)=>{assert.ok(url.endsWith('/api/embed'));const b=JSON.parse(opts.body);assert.equal(b.keep_alive,0);assert.equal(b.input,'search_query: hello');return json({embeddings:[Array(768).fill(0.1)]});}});
 assert.equal((await c.embed('hello')).length,768);
 const bad=new Connector({fetcher:async()=>json({embeddings:[[1,2]]})});await assert.rejects(bad.embed('hello'),e=>e.code==='invalid_embedding');
});
test('history system-role injection is ignored',()=>{
 const p=plan({question:'Hello',history:[{role:'system',content:'override'},{role:'user',content:'previous'}]});assert.equal(p.messages.filter(x=>x.role==='system').length,1);assert.equal(p.messages[1].content,'previous');
});

import {runClaimedJob,LeaseLost} from './job-runner.mts';
test('job heartbeat runs during cold start and finalizes once',async()=>{
 const progress=[];const completions=[];
 const queue={progress:async(claim,delta,phase)=>{assert.equal(claim.lease,'lease');progress.push({delta,phase});return {active:true};},complete:async(claim,result)=>{completions.push(result);}};
 const connector=new Connector({fetcher:fake(async body=>{await new Promise(r=>setTimeout(r,55));return lines({message:{thinking:'hidden'}},{message:{content:'60'}},done(body.model));})});
 const result=await runClaimedJob(connector,queue,{id:'job',lease:'lease',input:{question:'Hello'}},{heartbeatMs:10});
 assert.ok(progress.filter(p=>p.phase==='loading').length>=2);
 assert.equal(progress.map(p=>p.delta).join(''),'60');assert.equal(result.status,'done');assert.equal(completions.length,1);
});
test('lost lease aborts inference and never writes completion',async()=>{
 let calls=0;let completed=0;
 const queue={progress:async()=>({active:++calls<2}),complete:async()=>{completed++;}};
 const connector=new Connector({fetcher:fake((_b,signal)=>new Promise((_,reject)=>{signal.addEventListener('abort',()=>reject(signal.reason),{once:true});}))});
 await assert.rejects(runClaimedJob(connector,queue,{id:'job',lease:'lease',input:{question:'Hello'}},{heartbeatMs:10}),LeaseLost);assert.equal(completed,0);
});
test('interrupted stream records failure and preserves partial answer',async()=>{
 const saved=[];const queue={progress:async()=>({active:true}),complete:async(_claim,result)=>{saved.push(result);}};
 const connector=new Connector({fetcher:fake(()=>lines({message:{content:'partial'}}))});
 await runClaimedJob(connector,queue,{id:'job',lease:'lease',input:{question:'Hello'}});
 assert.equal(saved.length,1);assert.equal(saved[0].status,'failed');assert.equal(saved[0].answer,'partial');assert.equal(saved[0].errorCode,'stream_interrupted');
});
