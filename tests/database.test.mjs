import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile,readdir } from 'node:fs/promises';
import { PGlite } from '@electric-sql/pglite';
import { vector } from '@electric-sql/pglite-pgvector';

test('isolated PostgreSQL migration, ownership, worker leases, recovery, completion and cancellation',async()=>{
 const db=new PGlite({extensions:{vector}});
 try {
 await db.exec(`create role anon; create role authenticated; create role service_role;
 create schema auth; create table auth.users(id uuid primary key);
 create function auth.uid() returns uuid language sql stable as $$select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid$$;
 grant usage on schema auth to authenticated;
 create schema storage; create table storage.buckets(id text primary key,name text,public boolean,file_size_limit bigint);
 create table storage.objects(bucket_id text,name text);
 alter table storage.objects enable row level security;
 grant usage on schema storage to authenticated; grant select,insert on storage.objects to authenticated;
 create function storage.foldername(text) returns text[] language sql immutable as $$select (string_to_array($1,'/'))[1:1]$$;
 create publication supabase_realtime;`);
 for(const file of (await readdir('supabase/migrations')).sort())await db.exec(await readFile('supabase/migrations/'+file,'utf8'));
 const [alice,bob,worker]=Array.from({length:3},()=>crypto.randomUUID());
 const scalar=async(q,args=[])=>Object.values((await db.query(q,args)).rows[0])[0];
 const login=async(uid)=>{await db.exec('reset role');await db.query("select set_config('request.jwt.claim.sub',$1,false)",[uid]);await db.exec('set role authenticated')};
 for(const uid of [alice,bob,worker])await db.query('insert into auth.users values($1)',[uid]);
 await db.query('insert into model_providers(owner_id,worker_uid) values($1,$2)',[alice,worker]);
 await login(worker);await db.exec("select worker_online(array['local']);");
 await login(alice);
 const chat=await scalar('insert into conversations(title) values(\'Hello\') returning id');
 const file=await scalar("insert into attachments(name,bytes) values('a.txt',10) returning id");
 await db.query("insert into storage.objects values('workspace-files',$1)",[alice+'/'+file]);
 const submit=()=>scalar("select workspace_submit('chat',$1,'local','hello')",[chat]);
 const job=await submit();
 await db.exec("insert into memories(content) values('my private note'); insert into user_preferences(memory_enabled) values(true)");
 await login(bob);
 for(const table of ['conversations','messages','genERATION_jobs','memories','storage.objects'])assert.equal(await scalar('select count(*)::int from '+table),0);
 await assert.rejects(db.query("insert into storage.objects values('workspace-files',$1)",[alice+'/'+file]));
 await assert.rejects(submit());await assert.rejects(db.exec('select worker_claim()'));
 await login(worker);
 const old=await scalar('select worker_claim()');assert.equal(old.id,job);assert.equal(await scalar('select worker_claim()'),null);
 await db.exec('reset role');await db.query("update generation_jobs set expires_at=now()-interval '1 second' where id=$1",[job]);
 await login(worker);const fresh=await scalar('select worker_claim()');assert.notEqual(fresh.lease,old.lease);
 await assert.rejects(db.query('select worker_progress($1,$2,$3)',[job,old.lease,'old']));
 await db.query('select worker_progress($1,$2,$3)',[job,fresh.lease,'new']);
 assert.equal(await scalar("select content from worker_context($1,$2,'private',null,'v1')",[job,fresh.lease]),'my private note');
 await db.query("select worker_complete($1,$2,'Answer','{}',true)",[job,fresh.lease]);
 await login(alice);assert.equal(await scalar("select count(*)::int from messages"),2);
 const again=await submit();await db.query('select workspace_cancel($1)',[again]);await login(worker);
 assert.equal(await scalar('select worker_claim()'),null);
 }finally{await db.close()}
});

test('offline SQLite import SQL is repeatable, preserves pins and timestamps and rolls back',async()=>{
 const {mkdtemp,rm,readFile}=await import('node:fs/promises');
 const {tmpdir}=await import('node:os');const {join}=await import('node:path');
 const {execFileSync}=await import('node:child_process');
 const dir=await mkdtemp(join(tmpdir(),'chat-import-')),owner=crypto.randomUUID();
 const db=new PGlite();
 try{
 execFileSync('python',['-c',`from pathlib import Path
import sys
from scripts.migrate_sqlite import export
from ai_app.store import Store
p=Path(sys.argv[1]); s=Store(p/'chat.sqlite'); c=s.create(); s.add(c,'user','தமிழ்'); s.add(c,'assistant','Answer');export(s.path,p/'out',sys.argv[2],[c])`,dir,owner]);
 // Use schema-compatible destination tables here; full migrations run in the companion test.
 await db.exec(`create schema auth;create table auth.users(id uuid primary key);insert into auth.users values('${owner}');
 create table conversations(id uuid primary key,owner_id uuid,title text,pinned bool,created_at timestamptz,updated_at timestamptz,summary text,project_id uuid);
 create table messages(id uuid primary key,owner_id uuid,conversation_id uuid references conversations on delete cascade,role text,content text,created_at timestamptz);
 create table generation_jobs(conversation_id uuid);create table message_revisions(message_id uuid);`);
 const script=await readFile(join(dir,'out/import.sql'),'utf8');
 await db.exec(script);await db.exec(script);
 assert.deepEqual((await db.query('select content from messages order by created_at,id')).rows.map(x=>x.content),['தமிழ்','Answer']);
 assert.equal((await db.query('select pinned from conversations')).rows[0].pinned,true);
 await db.exec(await readFile(join(dir,'out/rollback.sql'),'utf8'));
 assert.equal((await db.query('select count(*)::int as n from conversations')).rows[0].n,0);
 }finally{await db.close();await rm(dir,{recursive:true,force:true})}
});

test('worker-free direct backend jobs enforce concurrency, modes, cancellation, rate limits, and owner isolation',async()=>{
 const db=new PGlite({extensions:{vector}});
 try {
  await db.exec(`create role anon; create role authenticated; create role service_role;
  create schema if not exists extensions; grant usage on schema extensions to authenticated;
  create schema auth; create table auth.users(id uuid primary key);
  create function auth.uid() returns uuid language sql stable as $$select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid$$;
  grant usage on schema auth to authenticated;
  create schema storage; create table storage.buckets(id text primary key,name text,public boolean,file_size_limit bigint);
  create table storage.objects(bucket_id text,name text);
  alter table storage.objects enable row level security;
  grant usage on schema storage to authenticated; grant select,insert on storage.objects to authenticated;
  create function storage.foldername(text) returns text[] language sql immutable as $$select (string_to_array($1,'/'))[1:1]$$;
  create publication supabase_realtime;`);
  for(const file of (await readdir('supabase/migrations')).sort())await db.exec(await readFile('supabase/migrations/'+file,'utf8'));

  const [alice,bob]=Array.from({length:2},()=>crypto.randomUUID());
  const scalar=async(q,args=[])=>Object.values((await db.query(q,args)).rows[0])[0];
  const login=async(uid)=>{await db.exec('reset role');await db.query("select set_config('request.jwt.claim.sub',$1,false)",[uid]);await db.exec('set role authenticated')};
  const asService=async()=>{await db.exec('reset role');await db.exec('set role service_role')};

  for(const uid of [alice,bob])await db.query('insert into auth.users values($1)',[uid]);

  await login(alice);
  const aliceChat=await scalar("insert into conversations(title) values('Direct chat') returning id");
  const aliceFile=await scalar("insert into attachments(name,bytes) values('doc.txt',12) returning id");
  await db.exec("insert into memories(content) values('alice secret memory'); insert into user_preferences(memory_enabled) values(true)");

  // Authenticated users cannot invoke service_role-only backend_* RPCs directly.
  await assert.rejects(db.query("select backend_job_start($1,'chat',$2,'tfm-8b:latest','fast','hi',null,45)",[alice,aliceChat]));

  await login(bob);
  const bobChat=await scalar("insert into conversations(title) values('Bob chat') returning id");

  // Service role starts a direct job for Alice with no model_providers row.
  await asService();
  const started=await scalar("select backend_job_start($1,'chat',$2,'tfm-8b:latest','fast','Hello direct',null,45)",[alice,aliceChat]);
  assert.equal(started.mode,'fast');
  assert.equal(started.has_knowledge,true);

  // Bounded concurrency = 1: Bob cannot start a second concurrent direct job while Alice's is running.
  await assert.rejects(
   db.query("select backend_job_start($1,'chat',$2,'tfm-8b:latest','deep','Concurrent',null,45)",[bob,bobChat]),
   /Inference busy/
  );

  // Cross-user isolation: Bob cannot start a job on Alice's conversation even via backend_job_start.
  await assert.rejects(
   db.query("select backend_job_start($1,'chat',$2,'tfm-8b:latest','standard','Steal',null,45)",[bob,aliceChat]),
   /Inference busy|Conversation unavailable/
  );

  // Complete Alice's job in Fast mode.
  await db.query("select backend_job_finish($1,$2,$3,'Direct answer','{\"eval_count\":4}','done','[]'::jsonb)",[alice,started.id,started.lease]);

  // Cross-user isolation after slot frees: Bob still cannot access Alice's conversation or attachment.
  await assert.rejects(
   db.query("select backend_job_start($1,'chat',$2,'tfm-8b:latest','standard','Steal',null,45)",[bob,aliceChat]),
   /Conversation unavailable/
  );
  await assert.rejects(
   db.query("select backend_job_start($1,'document',null,'nomic-embed-text:latest','standard',null,$2,45)",[bob,aliceFile]),
   /Attachment unavailable/
  );

  // Deep mode + cancellation: user calls workspace_cancel, heartbeat detects inactive, finish does not write assistant message.
  const deepJob=await scalar("select backend_job_start($1,'chat',$2,'tfm-8b:latest','deep','Think deeply',null,45)",[alice,aliceChat]);
  await login(alice);
  await db.query('select workspace_cancel($1)',[deepJob.id]);
  await asService();
  const hb=await scalar('select backend_job_heartbeat($1,$2,$3)',[alice,deepJob.id,deepJob.lease]);
  assert.equal(hb.active,false);
  assert.equal(hb.status,'cancelled');
  await db.query("select backend_job_finish($1,$2,$3,'Should not persist','{}','done','[]'::jsonb)",[alice,deepJob.id,deepJob.lease]);

  await login(alice);
  const msgs=(await db.query('select role,content from messages order by created_at,id')).rows;
  assert.deepEqual(msgs.map(m=>m.role),['user','assistant','user']);
  assert.equal(msgs[1].content,'Direct answer');

  // Stale lease recovery: expired running job releases the concurrency=1 slot.
  await asService();
  const staleJob=await scalar("select backend_job_start($1,'chat',$2,'tfm-8b:latest','standard','Stale turn',null,15)",[bob,bobChat]);
  await db.exec('reset role');
  await db.query("update generation_jobs set expires_at=now()-interval '1 second' where id=$1",[staleJob.id]);
  await asService();
  const recovered=await scalar("select backend_job_start($1,'chat',$2,'tfm-8b:latest','standard','After stale',null,45)",[bob,bobChat]);
  assert.equal(recovered.mode,'standard');
  await db.query("select backend_job_finish($1,$2,$3,'Bob reply','{}','done','[]'::jsonb)",[bob,recovered.id,recovered.lease]);

  // Per-minute burst rate limit (12 requests/min per owner).
  for(let i=0;i<10;i++){
   const j=await scalar("select backend_job_start($1,'chat',$2,'tfm-8b:latest','fast',$3,null,45)",[bob,bobChat,'msg '+i]);
   await db.query("select backend_job_finish($1,$2,$3,'ok','{}','done','[]'::jsonb)",[bob,j.id,j.lease]);
  }
  await assert.rejects(
   db.query("select backend_job_start($1,'chat',$2,'tfm-8b:latest','fast','burst',null,45)",[bob,bobChat]),
   /Rate limit exceeded/
  );
 }finally{await db.close()}
});

test('direct_* owner-scoped RPCs enforce single-slot concurrency, embeddings, modes, and cancellation',async()=>{
 const db=new PGlite({extensions:{vector}});
 try {
  await db.exec(`create role anon; create role authenticated; create role service_role;
  create schema if not exists extensions; grant usage on schema extensions to authenticated;
  create schema auth; create table auth.users(id uuid primary key);
  create function auth.uid() returns uuid language sql stable as $$select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid$$;
  grant usage on schema auth to authenticated;
  create schema storage; create table storage.buckets(id text primary key,name text,public boolean,file_size_limit bigint);
  create table storage.objects(bucket_id text,name text);
  alter table storage.objects enable row level security;
  grant usage on schema storage to authenticated; grant select,insert on storage.objects to authenticated;
  create function storage.foldername(text) returns text[] language sql immutable as $$select (string_to_array($1,'/'))[1:1]$$;
  create publication supabase_realtime;`);
  for(const file of (await readdir('supabase/migrations')).sort())await db.exec(await readFile('supabase/migrations/'+file,'utf8'));

  const [alice,bob]=Array.from({length:2},()=>crypto.randomUUID());
  const scalar=async(q,args=[])=>Object.values((await db.query(q,args)).rows[0])[0];
  const login=async(uid)=>{await db.exec('reset role');await db.query("select set_config('request.jwt.claim.sub',$1,false)",[uid]);await db.exec('set role authenticated')};
  for(const uid of [alice,bob])await db.query('insert into auth.users values($1)',[uid]);

  await login(alice);
  const chat=await scalar("insert into conversations(title) values('Direct RPC chat') returning id");
  const memId=await scalar("insert into memories(content) values('favorite color is teal') returning id");
  await db.exec("insert into user_preferences(memory_enabled) values(true)");

  const slot1=await scalar("select direct_acquire_slot('chat',null,60,12)");
  assert(slot1);
  await login(bob);
  assert.equal(await scalar("select direct_acquire_slot('embed',null,45,12)"),null);

  await login(alice);
  const routeCtx=await scalar("select direct_route_context($1,'chat')",[chat]);
  assert.equal(routeCtx.has_knowledge,true);
  assert.equal(await scalar("select direct_renew_slot($1,60)",[slot1]),true);
  const sub=await scalar("select direct_submit('chat',$1,'tfm-8b:latest','Hello',null,'deep','{\"confidence\":0.94}'::jsonb)",[chat]);
  assert.equal(sub.mode,'deep');
  assert.equal(sub.has_context,true);
  assert.equal(sub.has_embeddings,false);
  const storedMeta=await scalar("select routing_meta->>'confidence' from generation_jobs where id=$1",[sub.id]);
  assert.equal(storedMeta,'0.94');

  const vec='['+Array(768).fill(0.01).join(',')+']';
  await db.query("select direct_memory_index($1,'favorite color is teal','nomic-embed-text:latest',$2::extensions.vector)",[memId,vec]);
  assert.equal(await scalar("select count(*)::int from direct_memory_pending('nomic-embed-text:latest')"),0);
  assert.equal(await scalar("select content from direct_context($1,$2,'teal',$3::text,'nomic-embed-text:latest')",[sub.id,sub.lease,vec]),'favorite color is teal');

  assert.equal(await scalar("select direct_progress($1,$2,'hi')",[sub.id,sub.lease]),true);
  await db.query("select direct_complete($1,$2,'Answer','{\"eval_count\":3}',true,'[]'::jsonb,null)",[sub.id,sub.lease]);
  await db.query("select direct_release_slot($1)",[slot1]);

  await login(bob);
  const bobSlot=await scalar("select direct_acquire_slot('embed',null,45,12)");
  assert(bobSlot);
  await db.query("select direct_release_slot($1)",[bobSlot]);
 }finally{await db.close()}
});
