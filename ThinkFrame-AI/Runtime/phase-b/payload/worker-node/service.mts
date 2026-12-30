import {setTimeout as sleep} from 'node:timers/promises';
import {Connector} from './connector.mts';
import {CloudQueue,QueueError,registerModels,runQueueJob} from './supabase-queue.mts';
const mode=process.argv[2]??'check';
const env=process.env;
const controller=new AbortController();
process.once('SIGINT',()=>controller.abort());process.once('SIGTERM',()=>controller.abort());
const brief=(e:unknown)=>e instanceof QueueError?e.code:e instanceof Error?e.name:'unknown';
try{
 const connector=new Connector({url:env.OLLAMA_BASE_URL??'http://127.0.0.1:11434'});
 const queue=new CloudQueue({url:env.SUPABASE_URL??'',key:env.SUPABASE_PUBLISHABLE_KEY??'',email:env.WORKER_EMAIL??'',password:env.WORKER_PASSWORD??''});
 if(!['check','serve'].includes(mode))throw new QueueError('use_check_or_serve');
 await registerModels(connector,queue);
 console.log('TFM Node connector authenticated; all four models published.');
 if(mode==='check')console.log('Registration verified. No jobs claimed.');
 else {
  console.log('Listening for paired Supabase chat/retry jobs. Ctrl+C stops the connector.');
  let last=Date.now();
  while(!controller.signal.aborted){
   try{
    if(Date.now()-last>20000){await registerModels(connector,queue);last=Date.now();}
    const raw=await queue.rpc('node_worker_claim',{},controller.signal);
    if(raw){console.log('Claimed job; preparing model.');const result=await runQueueJob(connector,queue,raw,{semantic:env.TFM_NODE_SEMANTIC==='1',signal:controller.signal});console.log('Job outcome:',result.status);}
    else await sleep(1500,undefined,{signal:controller.signal});
   }catch(e){if(controller.signal.aborted)break;console.error('Worker request failed:',brief(e));await sleep(3000,undefined,{signal:controller.signal}).catch(()=>{});}
  }
 }
}catch(e){console.error('Connector startup failed:',brief(e));process.exitCode=1;}
