// Runs only against an isolated CLI stack and a loopback Ollama instance.
import assert from 'node:assert/strict';
import {execFileSync,spawn} from 'node:child_process';
import {setTimeout as delay} from 'node:timers/promises';
import {createClient} from '@supabase/supabase-js';
const status=JSON.parse(execFileSync('npx',['--no-install','supabase','status','-o','json'],{encoding:'utf8'}));
const url=status.API_URL;
assert(['localhost','127.0.0.1'].includes(new URL(url).hostname));
const pub=status.PUBLISHABLE_KEY||status.ANON_KEY;
const options={auth:{persistSession:false,autoRefreshToken:false,detectSessionInUrl:false}};
const client=()=>createClient(url,pub,options);
const admin=createClient(url,status.SECRET_KEY||status.SERVICE_ROLE_KEY,options);
function ok(r){if(r.error)throw Error(r.error.message);return r.data}
async function wait(fn,ms=120000){const end=Date.now()+ms;do{const result=await fn();if(result)return result;await delay(500)}while(Date.now()<end);throw Error('Timed out waiting for integration result')}
async function account(){
 const db=client(),password=crypto.randomUUID()+'Aa1!',email=crypto.randomUUID()+'@example.org';
 const signup=ok(await db.auth.signUp({email,password}));assert(signup.user.id);
 // Only the local fixture admin confirms delivery here. Verify before sign-in.
 if(!signup.session){assert((await db.auth.signInWithPassword({email,password})).error);
 ok(await admin.auth.admin.updateUserById(signup.user.id,{email_confirm:true}))}
 const user=ok(await db.auth.signInWithPassword({email,password})).user;
 assert.equal(ok(await db.auth.refreshSession()).user.id,user.id);
 return {db,email,password,id:user.id};
}
const alice=await account(),bob=await account(),worker=await account();
ok(await admin.from('model_providers').insert({owner_id:alice.id,worker_uid:worker.id}));
const model=process.env.TEST_OLLAMA_MODEL||'smollm2:135m';
const daemon=spawn('python',['-u','-m','ai_app.cloud_worker'],{env:{...process.env,SUPABASE_URL:url,SUPABASE_PUBLISHABLE_KEY:pub,WORKER_EMAIL:worker.email,WORKER_PASSWORD:worker.password},stdio:'inherit'});
const edge=async(body)=>ok(await alice.db.functions.invoke('workspace',{body})).data;
let channel;
try{
 await wait(async()=> (await edge({action:'models'})).some(m=>m.name===model));
 const chat=ok(await alice.db.from('conversations').insert({title:'Integration'}).select('id').single()).id;
 assert.equal(ok(await bob.db.from('conversations').select('id').eq('id',chat)).length,0);
 let observed=false;
 channel=alice.db.channel('test-events').on('postgres_changes',{event:'INSERT',schema:'public',table:'generation_events',filter:'owner_id=eq.'+alice.id},()=>{observed=true});
 await new Promise((resolve,reject)=>{const t=setTimeout(()=>reject(Error('Realtime subscription failed')),20000);channel.subscribe(s=>{if(s==='SUBSCRIBED'){clearTimeout(t);resolve()}})});
 const job=await edge({action:'chat',chat_id:chat,model,message:'Reply with hello.'});
 await wait(async()=>{const state=ok(await alice.db.from('generation_jobs').select('status').eq('id',job).single()).status;if(state==='failed')throw Error('Ollama job failed');return state==='done'});
 await wait(()=>observed,10000);
 const turns=ok(await alice.db.from('messages').select('role,content').eq('conversation_id',chat));
 assert(turns.some(m=>m.role==='assistant'&&m.content.trim()));
 const retry=await edge({action:'retry',chat_id:chat,model});await edge({action:'cancel',job:retry});
 assert.equal(ok(await alice.db.from('generation_jobs').select('status').eq('id',retry).single()).status,'cancelled');
 const bytes=new Blob(['private test document']);
 const a=ok(await alice.db.from('attachments').insert({name:'fixture.txt',bytes:bytes.size}).select('id').single());
 const path=alice.id+'/'+a.id;ok(await alice.db.storage.from('workspace-files').upload(path,bytes));
 assert.equal(await ok(await alice.db.storage.from('workspace-files').download(path)).text(),'private test document');
 assert((await bob.db.storage.from('workspace-files').download(path)).error);
 const job2=await edge({action:'document',attachment:a.id,model});
 await wait(async()=>{const j=ok(await alice.db.from('generation_jobs').select('status').eq('id',job2).single());if(j.status==='failed')throw Error('Document worker failed');return j.status==='done'});
 assert.equal(ok(await alice.db.from('document_chunks').select('content')).length,1);
 assert.equal(ok(await bob.db.from('document_chunks').select('content')).length,0);
 const recovery=ok(await admin.auth.admin.generateLink({type:'recovery',email:bob.email}));
 const recovered=client();
 ok(await recovered.auth.verifyOtp({type:'recovery',token_hash:recovery.properties.hashed_token}));
 const newPassword=crypto.randomUUID()+'Aa1!';
 ok(await recovered.auth.updateUser({password:newPassword}));
 ok(await recovered.auth.signOut());
 ok(await bob.db.auth.signInWithPassword({email:bob.email,password:newPassword}));
 ok(await alice.db.auth.signOut());assert.equal(ok(await alice.db.auth.getSession()).session,null);
 console.log('Passed local Auth, two-user isolation, Storage, Realtime, Edge, live Ollama, document indexing and cancellation');
}finally{
 if(channel)await alice.db.removeChannel(channel);daemon.kill();
 await Promise.all([bob.db.auth.signOut(),worker.db.auth.signOut()]);
}
