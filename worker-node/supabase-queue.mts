import {Connector,MODELS,imageToBase64} from './connector.mts';
import type {Message} from './connector.mts';
import {runClaimedJob} from './job-runner.mts';
import type {ClaimedJob,Completion,QueuePort} from './job-runner.mts';
import {validateVisionJpeg} from './image.mts';
import type {ResponseMode} from './routing.mts';
const UUID=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const REF=/\n\n\[TFM_IMAGE:([0-9a-f-]{36})\]$/i;
const MODELS_SET=new Set<string>(Object.values(MODELS));
const CHAT_MODELS=new Set<string>([MODELS.text,MODELS.fastVision,MODELS.deepVision]);
type Fetch=typeof fetch;
export class QueueError extends Error { code:string; constructor(code:string){super(code);this.code=code;this.name='QueueError';} }
export function cloudOrigin(raw:string){
 const u=new URL(raw);
 if (u.username||u.password||u.search||u.hash||u.pathname!=='/'||!(u.protocol==='https:'||(u.protocol==='http:'&&['localhost','127.0.0.1','[::1]'].includes(u.hostname)))) throw new QueueError('invalid_supabase_origin');
 return u.origin;
}
async function limited(res:Response,max:number):Promise<Uint8Array>{
 const length=Number(res.headers.get('content-length')??0);
 if(length>max){await res.body?.cancel().catch(()=>{});throw new QueueError('response_limit');}
 if(!res.body)return new Uint8Array();
 const r=res.body.getReader();let size=0;const chunks:Uint8Array[]=[];
 try{for(;;){const {done,value}=await r.read();if(done)break;size+=value.length;if(size>max)throw new QueueError('response_limit');chunks.push(value);}}
 finally{await r.cancel().catch(()=>{});r.releaseLock();}
 return Buffer.concat(chunks);
}
const json=(b:Uint8Array):any=>b.length?JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(b)):null;
export class CloudQueue {
 origin:string; key:string; email:string; password:string; fetcher:Fetch;
 private token=''; private refresh=''; private expires=0; private authTask?:Promise<string>;
 constructor(opts:{url:string;key:string;email:string;password:string;fetcher?:Fetch}){
  this.origin=cloudOrigin(opts.url);this.key=opts.key;this.email=opts.email;this.password=opts.password;this.fetcher=opts.fetcher??fetch;
  if(!this.key||!this.email||!this.password)throw new QueueError('missing_worker_credentials');
  if(this.key.startsWith('sb_secret_'))throw new QueueError('worker_requires_publishable_key');
  if(this.key.split('.').length===3){try{const claims=JSON.parse(Buffer.from(this.key.split('.')[1],'base64url').toString());if(claims.role!=='anon')throw new Error();}catch{throw new QueueError('worker_requires_publishable_key');}}
 }
 private async auth():Promise<string>{
  if(this.token&&Date.now()<this.expires)return this.token;
  if(this.authTask)return this.authTask;
  this.authTask=(async()=>{
   const refresh=Boolean(this.refresh);
   const res=await this.fetcher(this.origin+'/auth/v1/token?grant_type='+(refresh?'refresh_token':'password'),{method:'POST',headers:{apikey:this.key,'Content-Type':'application/json'},body:JSON.stringify(refresh?{refresh_token:this.refresh}:{email:this.email,password:this.password}),redirect:'error',signal:AbortSignal.timeout(15000)});
   if(!res.ok){await res.body?.cancel().catch(()=>{});this.token='';this.refresh='';throw new QueueError('worker_auth_'+res.status);}
   const a=json(await limited(res,100000));
   if(typeof a?.access_token!=='string'||typeof a?.refresh_token!=='string'||!Number.isFinite(a?.expires_in))throw new QueueError('invalid_worker_session');
   this.token=a.access_token;this.refresh=a.refresh_token;this.expires=Date.now()+Math.max(1,a.expires_in-60)*1000;return this.token;
  })();
  try{return await this.authTask;}finally{this.authTask=undefined;}
 }
 async rpc(name:string,body:Record<string,unknown>={},signal?:AbortSignal):Promise<any>{
  if(!['node_worker_online','node_worker_claim','node_worker_progress','node_worker_context','node_worker_complete','direct_release_slot'].includes(name))throw new QueueError('rpc_not_allowed');
  const auth=await this.auth();const deadline=AbortSignal.timeout(15000);
  const res=await this.fetcher(this.origin+'/rest/v1/rpc/'+name,{method:'POST',headers:{apikey:this.key,Authorization:'Bearer '+auth,'Content-Type':'application/json'},body:JSON.stringify(body),redirect:'error',signal:signal?AbortSignal.any([deadline,signal]):deadline});
  if(!res.ok){await res.body?.cancel().catch(()=>{});throw new QueueError(name+'_http_'+res.status);}
  return json(await limited(res,4_000_000));
 }
 async image(path:string,size:number,signal?:AbortSignal):Promise<string>{
  const parts=path.split('/');if(parts.length!==2||parts.some(p=>!UUID.test(p))||!Number.isInteger(size)||size<1||size>1048576)throw new QueueError('invalid_image_path');
  const auth=await this.auth();const deadline=AbortSignal.timeout(15000);
  const res=await this.fetcher(this.origin+'/storage/v1/object/authenticated/workspace-files/'+parts.map(encodeURIComponent).join('/'),{headers:{apikey:this.key,Authorization:'Bearer '+auth},redirect:'error',signal:signal?AbortSignal.any([deadline,signal]):deadline});
  if(!res.ok){await res.body?.cancel().catch(()=>{});throw new QueueError('image_unavailable');}
  const bytes=await limited(res,1048576);if(bytes.length!==size)throw new QueueError('image_size_mismatch');
  validateVisionJpeg(bytes);return imageToBase64(bytes);
 }
}
export function unpack(raw:any){
 if(!raw||!UUID.test(raw.id)||!UUID.test(raw.lease)||!UUID.test(raw.slot)||!CHAT_MODELS.has(raw.model)||!['chat','retry'].includes(raw.kind)||!['fast','standard','deep'].includes(raw.mode)||!Array.isArray(raw.messages))throw new QueueError('invalid_claim');
 const history:Message[]=raw.messages.filter((x:any)=>x&&(x.role==='user'||x.role==='assistant')&&typeof x.content==='string').slice(-24);
 let idx=history.length-1;while(idx>=0&&history[idx].role!=='user')idx--;
 if(idx<0)throw new QueueError('missing_user_turn');
 const question=history[idx].content.replace(REF,'');
 const expectedVision=raw.model!==MODELS.text;
 if(expectedVision!==Boolean(raw.needs_image)||expectedVision!==Boolean(REF.test(history[idx].content)))throw new QueueError('image_model_mismatch');
 if(raw.image&&raw.image.path?.split('/')[1]?.toLowerCase()!==REF.exec(history[idx].content)?.[1]?.toLowerCase())throw new QueueError('image_snapshot_mismatch');
 const job:ClaimedJob={id:raw.id,lease:raw.lease,input:{question,history:history.slice(0,idx).map(m=>({role:m.role,content:m.content.replace(REF,'')})),selectedModel:raw.model,selectedMode:raw.mode as ResponseMode}};
 return {job,slot:raw.slot as string,expectedVision};
}
export function metricShape(c:Completion){
 const m=c.metrics??{};const ms=(x:unknown)=>typeof x==='number'&&Number.isFinite(x)?Math.round(x*1000):null;
 return {load_duration_ms:ms(m.loadSeconds),total_ms:ms(m.totalSeconds),duration_ms:ms(m.wallSeconds),tokens_per_sec:m.tokensPerSecond??null,done_reason:m.doneReason??null,think:typeof m.mode==='string'?m.mode!=='fast':null,truncated:c.status==='truncated',partial_saved:c.status!=='done'&&Boolean(c.answer.trim())};
}
export async function runQueueJob(connector:Connector,db:CloudQueue,raw:any,opts:{semantic?:boolean;signal?:AbortSignal;heartbeatMs?:number}={}){
 const {job,slot,expectedVision}=unpack(raw);
 const claim={p_job:job.id,p_ticket:job.lease,p_slot:slot};
 const queue:QueuePort={
  async progress(_job,delta){await db.rpc('node_worker_progress',{...claim,p_delta:delta});return {active:true};},
  async complete(_job,c){await db.rpc('node_worker_complete',{...claim,p_answer:c.answer,p_metrics:metricShape(c),p_success:c.status==='done',p_error:c.status==='truncated'?'token_budget_exhausted':c.errorCode??null});}
 };
 try{
  return await runClaimedJob(connector,queue,job,{heartbeatMs:opts.heartbeatMs,signal:opts.signal,prepare:async signal=>{
   const references:string[]=[];
   if(typeof raw.summary==='string'&&raw.summary.trim())references.push(raw.summary.slice(0,1200));
   let image:string|undefined;
   if(expectedVision){if(!raw.image)throw new QueueError('image_unavailable');image=await db.image(raw.image.path,raw.image.bytes,signal);}
   if(raw.has_knowledge){
    let vector:string|null=null;
    if(opts.semantic&&!expectedVision){try{vector=JSON.stringify(await connector.embed(job.input.question.slice(0,3000),'query',signal));}catch{signal.throwIfAborted();}}
    const refs=await db.rpc('node_worker_context',{...claim,p_query:job.input.question.slice(0,3000),p_vector:vector},signal);
    if(Array.isArray(refs))for(const r of refs)if(typeof r?.content==='string')references.push(r.content.slice(0,1200));
   }
   return {image,references};
  }});
 } finally {
  // Fenced release; cannot release a newer holder's slot. Completion already releases on success.
  await db.rpc('direct_release_slot',{slot_ticket:slot,p_reason:'node_unwind'}).catch(()=>{});
 }
}
export async function registerModels(connector:Connector,db:CloudQueue){
 const info=await connector.info();const installed=info.filter(m=>m.installed&&MODELS_SET.has(m.model)).map(m=>m.model);
 if(installed.length!==4)throw new QueueError('required_models_missing');
 await db.rpc('node_worker_online',{models:installed});return installed;
}
