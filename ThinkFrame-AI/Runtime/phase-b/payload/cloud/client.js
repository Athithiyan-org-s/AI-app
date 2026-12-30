import {createClient} from '@supabase/supabase-js';
const db=createClient(CLOUD_URL,CLOUD_KEY,{auth:{flowType:'pkce',persistSession:true,autoRefreshToken:true}});
const shell=document.querySelector('.shell');
const by=id=>document.getElementById(id);
const node=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n};
function unwrap(result){if(result.error)throw result.error;return result.data}
let uid, project=null, channel, generationWake;
let recovery=new URLSearchParams(location.search).has('recovery');
const auth=node('section');auth.className='cloud-auth';auth.innerHTML=`
<h1>ThinkFrame AI</h1><form id="account-form"><h2>Sign in to your workspace</h2>
<label>Email<input id="email" type="email" autocomplete="username" required></label>
<label>Password<input id="password" type="password" minlength="8" autocomplete="current-password" required></label>
<button value="login">Sign in</button><button value="signup">Create account</button>
<button type="button" id="recover">Reset password</button></form>
<form id="reset-form" hidden><label>New password<input id="new-password" type="password" minlength="8" autocomplete="new-password" required></label><button>Save new password</button></form>
<p role="status" id="auth-status"></p>`;
document.body.prepend(auth);
function report(e){by('auth-status').textContent=e.message||String(e)}
by('account-form').onsubmit=async e=>{
 e.preventDefault();const credentials={email:by('email').value,password:by('password').value};
 try{if(e.submitter?.value==='signup'){unwrap(await db.auth.signUp({...credentials,options:{emailRedirectTo:location.origin}}));report('Check your email to confirm your registration.')}
 else unwrap(await db.auth.signInWithPassword(credentials));}catch(err){report(err)}
};
by('recover').onclick=async()=>{try{if(!by('email').reportValidity())return;
 unwrap(await db.auth.resetPasswordForEmail(by('email').value,{redirectTo:location.origin+'/?recovery=1'}));report('Check your email for a recovery link.');}catch(e){report(e)}};
by('reset-form').onsubmit=async e=>{e.preventDefault();try{unwrap(await db.auth.updateUser({password:by('new-password').value}));location.replace(location.pathname)}catch(err){report(err)}};
if(GOOGLE_ENABLED){const google=node('button','Continue with Google');google.onclick=async()=>{try{unwrap(await db.auth.signInWithOAuth({provider:'google',options:{redirectTo:location.origin}}))}catch(e){report(e)}};auth.append(google)}
async function callWorkspace(action,params={},signal){
 const {data:{session},error}=await db.auth.getSession();
 if(error||!session?.access_token)throw Error('Sign in required.');
 return await fetch(CLOUD_URL+'/functions/v1/workspace',{
  method:'POST',
  headers:{'Content-Type':'application/json',apikey:CLOUD_KEY,Authorization:'Bearer '+session.access_token},
  body:JSON.stringify({...params,action}),
  signal
 });
}
async function edge(action,params={}){
 const res=await callWorkspace(action,params);
 const payload=await res.json().catch(()=>({}));
 if(!res.ok){const err=Error(payload?.error||'Workspace request failed.');err.code=payload?.code||'';err.httpStatus=res.status;err.details=payload;throw err;}
 return payload.data;
}
const listModels=async()=>{
 const res=await callWorkspace('models');
 const payload=await res.json().catch(()=>({}));
 if(!res.ok){const err=Error(payload?.error||'Model discovery failed.');err.code=payload?.code||'';throw err;}
 if(Array.isArray(payload.data)){
  const models=[...new Set(payload.data.map(m=>m.name).filter(Boolean))];
  return {
   models,
   chat_models:models,
   embedding_models:[],
   loaded_models:[],
   execution:'worker',
   online:models.length>0,
   tunnel_status:models.length?'online':'tunnel_offline',
   message:models.length?null:'Worker offline or no models installed.'
  };
 }
 if(payload.data&&typeof payload.data==='object'){
  return payload.data;
 }
 return {models:[],chat_models:[],embedding_models:[],loaded_models:[],execution:'direct',online:false,tunnel_status:'tunnel_offline'};
};
const response=data=>Response.json(data);
async function rows(table,filters={},order){
 let q=db.from(table).select('*');
 for(const [key,val] of Object.entries(filters))q=q.eq(key,val);
 if(order)q=q.order(order,{ascending:order!=='updated_at'});
 return unwrap(await q);
}
async function turns(id){
 let all=[];
 for(let offset=0;;offset+=500){
 const page=unwrap(await db.from('messages').select('id,role,content,metadata,created_at').eq('conversation_id',id).order('created_at').order('id').range(offset,offset+499));
 all.push(...page.map(m=>({...m,stats:(m.metadata&&Object.keys(m.metadata).length)?m.metadata:null})));
 if(page.length<500)return mapArtifactsToTurns(id,all);
 }
}
async function mapArtifactsToTurns(conversationId,messages){
 const {data:arts,error}=await db.from('artifacts').select('id,conversation_id,message_id,job_id,tool_name,format,filename,mime_type,storage_bucket,storage_path,size_bytes,page_count,sha256,status,metadata,created_at').eq('conversation_id',conversationId).order('created_at').order('id');
 if(error||!Array.isArray(arts)||!arts.length)return messages;
 const byMsg=new Map();const unlinked=[];
 for(const a of arts){
  if(a.message_id){const list=byMsg.get(a.message_id)||[];list.push(a);byMsg.set(a.message_id,list);}
  else unlinked.push(a);
 }
 let lastAssistant=-1;
 for(let i=0;i<messages.length;i++){
  if(messages[i].role==='assistant')lastAssistant=i;
  messages[i].artifacts=byMsg.get(messages[i].id)||[];
 }
 if(unlinked.length&&lastAssistant>=0){
  messages[lastAssistant].artifacts=[...(messages[lastAssistant].artifacts||[]),...unlinked];
 }
 return messages;
}
async function streamJob(kind,b,signal){
 const res=await callWorkspace(kind,{...b,stream:true},signal);
 const ct=(res.headers.get('content-type')||'').toLowerCase();
 if(!res.ok){
  const payload=await res.json().catch(()=>({}));
  return Response.json({error:payload?.error||'Request failed.',code:payload?.code||''},{status:res.status});
 }
 if(ct.includes('ndjson')&&res.body){
  let jobId=null,cancelled=false,sawTerminal=false;
  const sendCancel=()=>{if(cancelled||!jobId)return Promise.resolve();cancelled=true;return edge('cancel',{job:jobId}).catch(()=>{})};
  const onAbort=()=>{void sendCancel()};
  signal?.addEventListener('abort',onAbort,{once:true});
  const reader=res.body.getReader(),decoder=new TextDecoder(),encoder=new TextEncoder();
  let buf='';
  return new Response(new ReadableStream({
   async start(controller){
    const forward=line=>{
     if(!line.trim())return;
     try{
      const ev=JSON.parse(line);
      if(ev.type==='meta'||ev.type==='job'){jobId=ev.job||ev.job_id;if(signal?.aborted)void sendCancel();controller.enqueue(encoder.encode(line+'\n'));return}
      if(ev.type==='done'||ev.type==='error')sawTerminal=true;
     }catch{}
     controller.enqueue(encoder.encode(line+'\n'));
    };
    try{
     for(;;){
      const {done,value}=await reader.read();
      if(done)break;
      buf+=decoder.decode(value,{stream:true});
      const lines=buf.split('\n');buf=lines.pop()||'';
      for(const line of lines)forward(line);
     }
     buf+=decoder.decode();
     if(buf.trim())forward(buf);
    }catch(e){
     if(!signal?.aborted)controller.enqueue(encoder.encode(JSON.stringify({type:'error',code:'stream_interrupted',message:e.message||'Connection interrupted.'})+'\n'));
    }finally{
     signal?.removeEventListener('abort',onAbort);
     if(signal?.aborted){await sendCancel();}
     else if(!sawTerminal){controller.enqueue(encoder.encode(JSON.stringify({type:'error',code:'stream_interrupted',partial_saved:true,resumable_continue:true,message:'Stream ended unexpectedly before completion.'})+'\n'));}
     await reader.cancel().catch(()=>{});reader.releaseLock();
     controller.close();
    }
   },
   cancel(){if(signal?.aborted)void sendCancel();reader.cancel().catch(()=>{})}
  }),{status:200,headers:{'Content-Type':'application/x-ndjson'}});
 }
 const payload=await res.json().catch(()=>({}));
 const job=payload.data;
 if(typeof job!=='string'||!job)return Response.json({error:'Invalid queued job response.'},{status:502});
 const cancel=()=>edge('cancel',{job}).catch(()=>{});
 signal?.addEventListener('abort',cancel,{once:true});if(signal?.aborted)await cancel();
 return new Response(new ReadableStream({async start(controller){
  const emit=e=>controller.enqueue(new TextEncoder().encode(JSON.stringify(e)+'\n'));
  let cursor=0,attempt=-1,phase='',seenDelta=false;
  const started=Date.now();
  try{
   for(;;){
    if(signal?.aborted)throw Error('Cancellation requested.');
    if(Date.now()-started>1200000)throw Error('Job is taking longer than the browser connection budget. Check the chat history before retrying.');
    const current=unwrap(await db.from('generation_jobs').select('status,attempt,model,mode,error_code,done_reason,termination_reason').eq('id',job).single());
    if(current.attempt!==attempt){attempt=current.attempt;cursor=0;seenDelta=false;phase='';emit({type:'meta',job,mode:current.mode,think:current.mode!=='fast',skippable:false});emit({type:'reset'});}
    if(current.status==='queued'&&phase!=='queued'){phase='queued';emit({type:'status',phase:'preparing',text:'Waiting for local inference connector...'});}
    if(current.status==='running'&&!seenDelta&&phase!=='loading'){phase='loading';emit({type:'status',phase:'loading',text:'Loading model...'});}
    const events=unwrap(await db.from('generation_events').select('id,delta').eq('job_id',job).eq('attempt',attempt).gt('id',cursor).order('id').limit(200));
    for(const event of events){if(event.delta){seenDelta=true;emit({type:'delta',text:event.delta});}cursor=event.id;}
    if(events.length===200)continue;
    if(['done','failed','cancelled'].includes(current.status)){
     const {data:usage}=await db.from('usage_logs').select('metrics').eq('job_id',job).maybeSingle();
     const stats=usage?.metrics||{model:current.model,mode:current.mode};
     emit({type:'stats',stats});
     if(current.status==='done')emit({type:'done'});
     else emit({type:'error',code:current.error_code||current.status,message:current.status==='cancelled'?'Generation cancelled.':current.error_code==='token_budget_exhausted'?'Token budget reached. Partial answer saved.':'Local inference '+(current.error_code||'failed')+'.',partial_saved:Boolean(stats.partial_saved),truncated:Boolean(stats.truncated),done_reason:current.done_reason,stats});
     break;
    }
    await new Promise(resolve=>{const timer=setTimeout(resolve,1500);generationWake=()=>{clearTimeout(timer);resolve()}});
   }
  }catch(e){emit({type:'error',message:e.message})}
  finally{signal?.removeEventListener('abort',cancel);generationWake=null;controller.close()}
 }}),{status:200,headers:{'Content-Type':'application/x-ndjson'}});
}
const inFlightDeletes=new Map();
async function registerChatUpload(chatId,uploaded){
 if(!uploaded||!uploaded.name)return;
 let blob;
 if(uploaded.kind==='image'){
  if(typeof uploaded.base64!=='string'||uploaded.base64.length>1398104)throw Error('Prepared image exceeds 1 MB.');
  const raw=atob(uploaded.base64);
  if(!raw.length||raw.length>1048576)throw Error('Invalid prepared image size.');
  const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));
  blob=new Blob([bytes],{type:'image/jpeg'});
 }else{
  if(typeof uploaded.text!=='string')return;
  blob=new Blob([uploaded.text],{type:'text/plain;charset=utf-8'});
 }
 const size=Math.max(1,blob.size);
 const att=unwrap(await db.from('attachments').insert({name:uploaded.name.slice(0,255),bytes:size,conversation_id:chatId,project_id:null}).select('id').single());
 try{
  unwrap(await db.from('conversation_attachments').insert({conversation_id:chatId,attachment_id:att.id}));
  unwrap(await db.storage.from('workspace-files').upload(uid+'/'+att.id,blob,{contentType:blob.type}));
  return att.id;
 }catch(e){
  await db.storage.from('workspace-files').remove([uid+'/'+att.id]).catch(()=>{});
  await db.from('attachments').delete().eq('id',att.id).then(()=>{},()=>{});
  throw e;
 }
}
window.workspaceFetch=async(path,options={})=>{
 try{
 const b=options.body?JSON.parse(options.body):{}, method=options.method||'GET';
 if(path==='/api/config'){unwrap(await db.from('profiles').select('owner_id').limit(1));return response({provider:'ollama',model:'tfm-8b:latest'})}
 if(path==='/api/models')return response(await listModels());
 if(path==='/api/tools')return response({tools:await edge('tools')});
 if(path==='/api/slot-status')return response(await edge('slot_status'));
 if(path==='/api/usage-summary')return response(await edge('usage_summary'));
 if(path==='/api/embed')return response(await edge('embed',b));
 if(path==='/api/cancel'&&method==='POST')return response(await edge('cancel',b));
 if(path.startsWith('/api/artifacts/')){
  const parts=path.split('/').filter(Boolean);
  const artId=parts[2];
  if(parts[3]==='download'&&method==='GET'){
   const art=unwrap(await db.from('artifacts').select('id,filename,mime_type,storage_bucket,storage_path,size_bytes,page_count').eq('id',artId).maybeSingle());
   if(!art)return Response.json({error:'Artifact not found or unauthorized.'},{status:404});
   const blob=unwrap(await db.storage.from(art.storage_bucket).download(art.storage_path));
   return new Response(blob,{status:200,headers:{'Content-Type':art.mime_type||'application/pdf','X-Artifact-Filename':art.filename||'document.pdf'}});
  }
  if(method==='DELETE')return response(await edge('artifact_delete',{artifact_id:artId}));
 }
 if(path==='/api/artifacts'&&method==='GET'){
  return response({artifacts:await edge('artifacts',{})});
 }
 if(path==='/api/chats'){
  if(method==='GET')return response({chats:await rows('conversations',project?{project_id:project}:{},'updated_at')});
  const id=b.fork?await edge('fork',b.fork):unwrap(await db.from('conversations').insert({title:'New chat',project_id:project}).select('id').single()).id;
  return response({id});
 }
 if(path.startsWith('/api/chats/')){
  const urlObj=new URL(path,location.origin);
  const parts=urlObj.pathname.split('/').filter(Boolean);
  const id=parts[2];
  if(parts[3]==='delete-preview'&&method==='GET'){
   return response(await edge('chat_delete_preview',{chat_id:id}));
  }
  if(method==='GET'){const chat=unwrap(await db.from('conversations').select('*').eq('id',id).single());return response({...chat,messages:await turns(id)})}
  if(method==='DELETE'){
   if(inFlightDeletes.has(id))return Response.json(await inFlightDeletes.get(id));
   const deleteFiles=b.delete_files===true||urlObj.searchParams.get('delete_files')==='1';
   const run=edge('chat_delete',{chat_id:id,delete_files:deleteFiles});
   inFlightDeletes.set(id,run);
   try{return response(await run)}
   finally{inFlightDeletes.delete(id)}
  }
  unwrap(await db.from('conversations').update(b).eq('id',id));
  return response({ok:true});
 }
 if(path==='/api/chat'&&b.uploaded_file&&b.chat_id){
  const uploadId=await registerChatUpload(b.chat_id,b.uploaded_file);
  if(b.uploaded_file.kind==='image'){
   if(!uploadId)throw Error('Image upload failed.');
   b.image_attachment_id=uploadId;
  }
  delete b.uploaded_file;
 }
 return await streamJob(path==='/api/retry'?'retry':path==='/api/continue'?'continue':'chat',b,options.signal);
 }catch(e){return Response.json({error:e.message,code:e.code||''},{status:e.httpStatus||400})}
};
function subscribe(){
 channel=db.channel('workspace-'+uid);
 for(const table of ['generation_events','generation_jobs','conversations','messages','artifacts','documents','model_providers','ai_models']){
  channel.on('postgres_changes',{event:'*',schema:'public',table,filter:'owner_id=eq.'+uid},()=>{
   if(table.startsWith('generation_'))generationWake?.();
   else scheduleRefresh();
  });
 }
 channel.subscribe(status=>{if(status==='SUBSCRIBED')scheduleRefresh()});
}
let syncTimer;
function scheduleRefresh(){clearTimeout(syncTimer);syncTimer=setTimeout(()=>window.dispatchEvent(new Event('workspace-sync')),300)}
function labeled(parent,label,control){const el=node('label',label);el.append(control);parent.append(el);return control}
function action(parent,text,fn){
 const b=node('button',text);b.type='button';b.onclick=async()=>{b.disabled=true;try{await fn()}catch(e){by('cloud-feedback').textContent=e.message}finally{b.disabled=false}};parent.append(b);return b;
}
function setupPanel(){
 const panel=node('section');panel.className='cloud-panel';
 const dialog=by('preferences');dialog.append(panel);
 panel.innerHTML='<h3>Cloud workspace</h3><p id="cloud-feedback" role="status"></p>';
 const projects=labeled(panel,'Current project',node('select'));
 const projectName=labeled(panel,'New project name',node('input'));
 action(panel,'Create project',async()=>{unwrap(await db.from('projects').insert({name:projectName.value.trim()}));projectName.value='';await refreshPanel()});
 projects.onchange=()=>{project=projects.value||null;window.dispatchEvent(new Event('workspace-project'))};
 const memoryEnabled=labeled(panel,'Use saved memories',node('input'));memoryEnabled.type='checkbox';
 const memory=node('textarea');labeled(panel,'Memory',memory);memory.maxLength=4000;
 const memoryList=labeled(panel,'Saved memories',node('select'));
 let stored=[];
 memoryList.onchange=()=>{memory.value=stored.find(m=>m.id===memoryList.value)?.content||''};
 action(panel,'Save memory',async()=>{const value={content:memory.value.trim()};unwrap(await (memoryList.value?db.from('memories').update(value).eq('id',memoryList.value):db.from('memories').insert(value)));if(memoryEnabled.checked){edge('memory_index').catch(()=>{})}await refreshPanel()});
 action(panel,'Delete selected memory',async()=>{if(memoryList.value){unwrap(await db.from('memories').delete().eq('id',memoryList.value));await refreshPanel()}});
 const file=labeled(panel,'Document library',node('input'));file.type='file';file.accept='.pdf,.docx,.txt,.csv,.json,.md,.py,.js,.ts,.css,.html,.sql,.c,.cpp,.rs,.go,.java';
 action(panel,'Upload and index',async()=>{
  const f=file.files[0];if(!f||!f.size||f.size>5242880)throw Error('Choose a document up to 5 MiB.');
  const model=by('model').value||'';
  const activeChatId=document.querySelector('.chat-name[aria-current="true"]')?.closest('.chat-item')?.dataset.chatId||null;
  by('cloud-feedback').textContent='Indexing document…';
  const a=unwrap(await db.from('attachments').insert({name:f.name,bytes:f.size,conversation_id:activeChatId,project_id:activeChatId?null:project}).select('id').single());
  if(activeChatId){unwrap(await db.from('conversation_attachments').insert({conversation_id:activeChatId,attachment_id:a.id}))}
  unwrap(await db.storage.from('workspace-files').upload(uid+'/'+a.id,f,{contentType:'application/octet-stream'}));
  await edge('document',{attachment:a.id,model});by('cloud-feedback').textContent='Document indexed.';await refreshPanel();
 });
 const docs=node('ul');panel.append(docs);
 const genHeading=node('h4','Generated files');genHeading.hidden=true;panel.append(genHeading);
 const artList=node('ul');panel.append(artList);
 const summary=node('p');panel.append(summary);
 const usage=node('p');panel.append(usage);
 action(panel,'Summarize current chat',async()=>{const chat=document.querySelector('.chat-name[aria-current="true"]')?.closest('.chat-item')?.dataset.chatId;if(!chat)throw Error('Select a conversation first.');
 by('cloud-feedback').textContent='Generating summary…';
 const res=await streamJob('summary',{chat_id:chat,model:by('model').value||''});
 if(!res.ok){const err=await res.json().catch(()=>({}));throw Error(err.error||'Summary failed.')}
 const reader=res.body.getReader(),dec=new TextDecoder();let buf='';
 for(;;){const {done,value}=await reader.read();if(done)break;buf+=dec.decode(value,{stream:true});const lines=buf.split('\n');buf=lines.pop()||'';for(const l of lines){if(!l.trim())continue;const ev=JSON.parse(l);if(ev.type==='error')throw Error(ev.message)}}
 by('cloud-feedback').textContent='Summary updated.';await refreshPanel()});
 action(panel,'Sign out',async()=>{unwrap(await db.auth.signOut());location.reload()});
 async function preferences(){unwrap(await db.from('user_preferences').upsert({owner_id:uid,memory_enabled:memoryEnabled.checked,appearance:by('appearance').value}))}
 memoryEnabled.onchange=()=>preferences().catch(e=>by('cloud-feedback').textContent=e.message);
 by('appearance').addEventListener('change',()=>preferences().catch(e=>by('cloud-feedback').textContent=e.message));
 by('display-name').addEventListener('change',()=>db.from('profiles').upsert({owner_id:uid,display_name:by('display-name').value}).then(r=>{if(r.error)by('cloud-feedback').textContent=r.error.message}));
 async function refreshPanel(){
  const selected=document.querySelector('.chat-name[aria-current="true"]')?.closest('.chat-item')?.dataset.chatId;
  summary.textContent=selected?(unwrap(await db.from('conversations').select('summary').eq('id',selected).maybeSingle())?.summary||''):'';
  const [ps,ms,attachments,documents,logs,artifacts]=await Promise.all([rows('projects'),rows('memories'),rows('attachments'),rows('documents'),edge('usage'),edge('artifacts',{}).catch(()=>[])]);
  projects.replaceChildren(new Option('All conversations',''),...ps.map(x=>new Option(x.name,x.id)));projects.value=project||'';
  stored=ms;memoryList.replaceChildren(new Option('New memory',''),...ms.map(x=>new Option(x.content.slice(0,40),x.id)));memory.value='';
  docs.replaceChildren();for(const a of attachments){const li=node('li',a.name+' · '+(documents.find(d=>d.attachment_id===a.id)?.status||'Pending indexing'));docs.append(li);
   action(li,'Download',async()=>{const blob=unwrap(await db.storage.from('workspace-files').download(uid+'/'+a.id));const link=node('a');link.href=URL.createObjectURL(blob);link.download=a.name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)})}
  artList.replaceChildren();const readyArts=(artifacts||[]).filter(x=>x.status==='ready');genHeading.hidden=!readyArts.length;
  for(const art of readyArts){const li=node('li',art.filename+' ('+Math.max(1,Math.round((art.size_bytes||0)/1024))+' KB)');artList.append(li);
   action(li,'Download',async()=>{const blob=unwrap(await db.storage.from(art.storage_bucket||'workspace-artifacts').download(art.storage_path));const link=node('a');link.href=URL.createObjectURL(blob);link.download=art.filename;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)})}
  usage.textContent=attachments.reduce((s,x)=>s+x.bytes,0)+' bytes registered · '+logs.length+' recent completed jobs';
 }
 window.addEventListener('workspace-sync',()=>{if(dialog.open && !panel.contains(document.activeElement))refreshPanel().catch(e=>by('cloud-feedback').textContent=e.message)});
 by('settings').addEventListener('click',()=>refreshPanel().catch(e=>by('cloud-feedback').textContent=e.message));
}
async function boot(session){
 if(!session){if(uid){location.reload();return}shell.hidden=true;auth.hidden=false;return}
 if(recovery){auth.hidden=false;by('account-form').hidden=true;by('reset-form').hidden=false;return}
 if(uid){if(uid!==session.user.id)location.reload();return}
 uid=session.user.id;auth.hidden=true;shell.hidden=false;
 const script=node('script');script.src='/app.js';script.onload=async()=>{
 setupPanel();subscribe();
 document.querySelector('.sidebar-bottom small').textContent=session.user.email||'Signed in';
 if(!by('sidebar-signout')){
  const signout=node('button');signout.id='sidebar-signout';signout.type='button';signout.className='icon icon-subtle sign-out-btn';signout.title='Sign out';signout.setAttribute('aria-label','Sign out');
  signout.textContent='↪';signout.onclick=async()=>{unwrap(await db.auth.signOut());location.reload()};
  document.querySelector('.sidebar-bottom')?.append(signout);
 }
 for(const heading of document.querySelectorAll('#preferences h3')){
  if(heading.textContent==='Data and privacy')heading.nextElementSibling.textContent='Your account stores conversations and documents in Supabase. AI inference runs securely through your configured backend.';
  if(heading.textContent==='General')heading.nextElementSibling.textContent='Cloud workspace · ThinkFrame AI';
 }
 try{const [profile,pref]=await Promise.all([rows('profiles'),rows('user_preferences')]);
 by('display-name').value=profile[0]?.display_name||'';by('display-name').dispatchEvent(new Event('input'));
 document.querySelector('.cloud-panel input[type=checkbox]').checked=pref[0]?.memory_enabled||false;
 by('appearance').value=pref[0]?.appearance||'system';by('appearance').onchange();
 }catch(e){by('cloud-feedback').textContent=e.message}
 };document.head.append(script);
}
db.auth.onAuthStateChange((event,session)=>{if(event==='PASSWORD_RECOVERY')recovery=true;setTimeout(()=>boot(session),0)});
