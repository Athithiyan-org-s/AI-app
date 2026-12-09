import {createClient} from '@supabase/supabase-js';
const db=createClient(CLOUD_URL,CLOUD_KEY,{auth:{flowType:'pkce',persistSession:true,autoRefreshToken:true}});
const shell=document.querySelector('.shell');
const by=id=>document.getElementById(id);
const node=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n};
function unwrap(result){if(result.error)throw result.error;return result.data}
let uid, project=null, channel, generationWake;
let recovery=new URLSearchParams(location.search).has('recovery');
const auth=node('section');auth.className='cloud-auth';auth.innerHTML=`
<h1>AI App</h1><form id="account-form"><h2>Sign in to your workspace</h2>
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
async function edge(action,params={}){
 const {data,error}=await db.functions.invoke('workspace',{body:{...params,action}});
 if(error)throw Error(data?.error||'Workspace request failed. Check your worker connection.');
 return data.data;
}
const listModels=async()=>[...new Set((await edge('models')).map(m=>m.name))];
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
 const page=unwrap(await db.from('messages').select('id,role,content,created_at').eq('conversation_id',id).order('created_at').order('id').range(offset,offset+499));
 all.push(...page);if(page.length<500)return all;
 }
}
async function streamJob(kind,b,signal){
 const job=await edge(kind,b);
 const cancel=()=>edge('cancel',{job}).catch(()=>{});
 signal.addEventListener('abort',cancel,{once:true});if(signal.aborted)await cancel();
 return new Response(new ReadableStream({async start(controller){
  const emit=e=>controller.enqueue(new TextEncoder().encode(JSON.stringify(e)+'\n'));
  let cursor=0,attempt=0;
  try{
   for(;;){
    if(signal.aborted)throw Error('Cancellation requested.');
    const current=unwrap(await db.from('generation_jobs').select('status,attempt').eq('id',job).single());
    if(current.attempt!==attempt){attempt=current.attempt;cursor=0;emit({type:'reset'})}
    const events=unwrap(await db.from('generation_events').select('id,delta').eq('job_id',job).eq('attempt',attempt).gt('id',cursor).order('id').limit(200));
    for(const event of events){emit({type:'delta',text:event.delta});cursor=event.id}
    if(events.length===200)continue;
    if(current.status==='done'){emit({type:'done'});break}
    if(['failed','cancelled'].includes(current.status))throw Error('Generation '+current.status);
    await new Promise(resolve=>{const timer=setTimeout(resolve,1500);generationWake=()=>{clearTimeout(timer);resolve()}});
   }
  }catch(e){emit({type:'error',message:e.message})}
  finally{signal.removeEventListener('abort',cancel);generationWake=null;controller.close()}
 }}));
}
window.workspaceFetch=async(path,options={})=>{
 try{
 const b=options.body?JSON.parse(options.body):{}, method=options.method||'GET';
 if(path==='/api/config'){unwrap(await db.from('profiles').select('owner_id').limit(1));return response({provider:'ollama',model:''})}
 if(path==='/api/models')return response({models:await listModels()});
 if(path==='/api/chats'){
  if(method==='GET')return response({chats:await rows('conversations',project?{project_id:project}:{},'updated_at')});
  const id=b.fork?await edge('fork',b.fork):unwrap(await db.from('conversations').insert({title:'New chat',project_id:project}).select('id').single()).id;
  return response({id});
 }
 if(path.startsWith('/api/chats/')){
  const id=path.split('/').pop();
  if(method==='GET'){const chat=unwrap(await db.from('conversations').select('*').eq('id',id).single());return response({...chat,messages:await turns(id)})}
  unwrap(await (method==='DELETE'?db.from('conversations').delete():db.from('conversations').update(b)).eq('id',id));
  return response({ok:true});
 }
 return await streamJob(path==='/api/retry'?'retry':'chat',b,options.signal);
 }catch(e){return Response.json({error:e.message},{status:400})}
};
function subscribe(){
 channel=db.channel('workspace-'+uid);
 for(const table of ['generation_events','generation_jobs','conversations','messages','documents','model_providers','ai_models']){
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
 action(panel,'Save memory',async()=>{const value={content:memory.value.trim()};unwrap(await (memoryList.value?db.from('memories').update(value).eq('id',memoryList.value):db.from('memories').insert(value)));await refreshPanel()});
 action(panel,'Delete selected memory',async()=>{if(memoryList.value){unwrap(await db.from('memories').delete().eq('id',memoryList.value));await refreshPanel()}});
 const file=labeled(panel,'Document library',node('input'));file.type='file';file.accept='.pdf,.docx,.txt,.csv,.json,.md,.py,.js,.ts,.css,.html,.sql,.c,.cpp,.rs,.go,.java';
 action(panel,'Upload and index',async()=>{
  const f=file.files[0];if(!f||!f.size||f.size>5242880)throw Error('Choose a document up to 5 MiB.');
  const model=by('model').value;if(!model)throw Error('Connect an inference worker first.');
  const a=unwrap(await db.from('attachments').insert({name:f.name,bytes:f.size}).select('id').single());
  unwrap(await db.storage.from('workspace-files').upload(uid+'/'+a.id,f,{contentType:'application/octet-stream'}));
  await edge('document',{attachment:a.id,model});await refreshPanel();
 });
 const docs=node('ul');panel.append(docs);
 const summary=node('p');panel.append(summary);
 const usage=node('p');panel.append(usage);
 action(panel,'Summarize current chat',async()=>{const chat=document.querySelector('.chat-name[aria-current="true"]')?.closest('.chat-item')?.querySelector('[data-pin]')?.dataset.pin;if(!chat)throw Error('Select a conversation first.');
 await edge('summary',{chat_id:chat,model:by('model').value});by('cloud-feedback').textContent='Summary queued.'});
 action(panel,'Sign out',async()=>{unwrap(await db.auth.signOut());location.reload()});
 async function preferences(){unwrap(await db.from('user_preferences').upsert({owner_id:uid,memory_enabled:memoryEnabled.checked,appearance:by('appearance').value}))}
 memoryEnabled.onchange=()=>preferences().catch(e=>by('cloud-feedback').textContent=e.message);
 by('appearance').addEventListener('change',()=>preferences().catch(e=>by('cloud-feedback').textContent=e.message));
 by('display-name').addEventListener('change',()=>db.from('profiles').upsert({owner_id:uid,display_name:by('display-name').value}).then(r=>{if(r.error)by('cloud-feedback').textContent=r.error.message}));
 async function refreshPanel(){
  const selected=document.querySelector('.chat-name[aria-current="true"]')?.closest('.chat-item')?.querySelector('[data-pin]')?.dataset.pin;
  summary.textContent=selected?(unwrap(await db.from('conversations').select('summary').eq('id',selected).maybeSingle())?.summary||''):'';
  const [ps,ms,attachments,documents,logs]=await Promise.all([rows('projects'),rows('memories'),rows('attachments'),rows('documents'),edge('usage')]);
  projects.replaceChildren(new Option('All conversations',''),...ps.map(x=>new Option(x.name,x.id)));projects.value=project||'';
  stored=ms;memoryList.replaceChildren(new Option('New memory',''),...ms.map(x=>new Option(x.content.slice(0,40),x.id)));memory.value='';
  docs.replaceChildren();for(const a of attachments){const li=node('li',a.name+' · '+(documents.find(d=>d.attachment_id===a.id)?.status||'Pending indexing'));docs.append(li);
   action(li,'Download',async()=>{const blob=unwrap(await db.storage.from('workspace-files').download(uid+'/'+a.id));const link=node('a');link.href=URL.createObjectURL(blob);link.download=a.name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)})}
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
 for(const heading of document.querySelectorAll('#preferences h3')){
  if(heading.textContent==='Data and privacy')heading.nextElementSibling.textContent='Your account stores conversations and documents in Supabase. Your paired worker processes AI requests locally.';
  if(heading.textContent==='General')heading.nextElementSibling.textContent='Cloud workspace · AI App';
 }
 try{const [profile,pref]=await Promise.all([rows('profiles'),rows('user_preferences')]);
 by('display-name').value=profile[0]?.display_name||'';by('display-name').dispatchEvent(new Event('input'));
 document.querySelector('.cloud-panel input[type=checkbox]').checked=pref[0]?.memory_enabled||false;
 by('appearance').value=pref[0]?.appearance||'system';by('appearance').onchange();
 }catch(e){by('cloud-feedback').textContent=e.message}
 };document.head.append(script);
}
db.auth.onAuthStateChange((event,session)=>{if(event==='PASSWORD_RECOVERY')recovery=true;setTimeout(()=>boot(session),0)});
