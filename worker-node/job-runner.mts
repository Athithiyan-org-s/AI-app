import {ConnectorError} from './connector.mts';
import type {Connector,Input} from './connector.mts';

// Adapter boundary. The real Supabase RPC binding must verify its lease, cancellation,
// tenant/attachment authorization and completion semantics before being enabled.
export type ClaimedJob = {
  id: string;
  lease: string;
  input: Pick<Input,'question'|'history'|'image'|'selectedModel'|'selectedMode'|'references'>;
};
export type Completion = {
  status: 'done'|'failed'|'cancelled'|'truncated';
  answer: string;
  metrics?: Record<string,unknown>;
  errorCode?: string;
};
export interface QueuePort {
  progress(job: Pick<ClaimedJob,'id'|'lease'>,delta:string,phase:'loading'|'generating'): Promise<{active:boolean}>;
  complete(job: Pick<ClaimedJob,'id'|'lease'>,completion:Completion): Promise<void>;
}
export class LeaseLost extends Error {
  constructor(){super('Job lease lost or queue progress failed; stopped without committing.');this.name='LeaseLost';}
}

export async function runClaimedJob(connector:Connector,queue:QueuePort,job:ClaimedJob,opts:{heartbeatMs?:number;signal?:AbortSignal;prepare?:(signal:AbortSignal)=>Promise<Partial<ClaimedJob['input']>>}={}) {
  const heartbeatMs=opts.heartbeatMs??2000;
  if (!Number.isFinite(heartbeatMs)||heartbeatMs<5||heartbeatMs>10000) throw Error('Invalid heartbeat interval.');
  const controller=new AbortController();
  const signal=opts.signal?AbortSignal.any([controller.signal,opts.signal]):controller.signal;
  const claim={id:job.id,lease:job.lease};
  let pending='',answer='',phase:'loading'|'generating'='loading';
  let failure:LeaseLost|undefined;
  let writing:Promise<void>|undefined;
  // Serialize writes. Never automatically retry an ambiguous progress response:
  // the database may already have committed it. The lease/recovery mechanism owns retries.
  const flush=async()=>{
    if (failure) throw failure;
    if (writing) {await writing;return;}
    const delta=pending;pending='';
    writing=(async()=>{
      try {
        if (!(await queue.progress(claim,delta,phase)).active) throw new LeaseLost();
      } catch {failure=new LeaseLost();controller.abort(failure);throw failure;}
    })();
    try {await writing;} finally {writing=undefined;}
  };
  await flush();
  const interval=setInterval(()=>{void flush().catch(()=>{});},heartbeatMs);
  let completion:Completion;
  try {
    const prepared=opts.prepare ? await opts.prepare(signal) : {};
    signal.throwIfAborted();
    const result=await connector.generate({...job.input,...prepared,signal,onDelta:(delta)=>{phase='generating';answer+=delta;pending+=delta;}});
    completion={status:result.truncated?'truncated':'done',answer:result.answer,metrics:{...result.timing,model:result.model,mode:result.mode,doneReason:result.doneReason}};
  } catch (error) {
    const code=error instanceof ConnectorError?error.code:'inference_error';
    completion={status:signal.aborted?'cancelled':'failed',answer,errorCode:code};
  } finally {clearInterval(interval);}
  // Flush any outstanding delta after the last in-flight write, then commit once.
  if (writing) await writing;
  if(failure)throw failure;
  await flush();
  if(failure)throw failure;
  await queue.complete(claim,completion);
  return completion;
}
