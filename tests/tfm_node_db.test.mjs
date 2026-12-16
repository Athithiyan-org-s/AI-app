import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile,readdir} from 'node:fs/promises';
import {PGlite} from '@electric-sql/pglite';
import {vector} from '@electric-sql/pglite-pgvector';

test('Node queue SQL: paired workers, shared slot, image isolation, lease fencing, completion, retry and cancellation',async()=>{
 const db=new PGlite({extensions:{vector}});
 try{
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

 if(!(await db.query("select to_regprocedure('public.node_worker_claim()') is not null as present")).rows[0].present) await db.exec(await readFile('worker-node/phase-b.sql','utf8'));
 const [alice,bob,worker,otherWorker]=Array.from({length:4},()=>crypto.randomUUID());
 const scalar=async(q,args=[])=>Object.values((await db.query(q,args)).rows[0])[0];
 const login=async(uid)=>{await db.exec('reset role');await db.query("select set_config('request.jwt.claim.sub',$1,false)",[uid]);await db.exec('set role authenticated')};
 for(const uid of [alice,bob,worker,otherWorker])await db.query('insert into auth.users values($1)',[uid]);
 await db.query('insert into model_providers(owner_id,worker_uid) values($1,$2),($3,$4)',[alice,worker,bob,otherWorker]);
 const online="select node_worker_online(array['tfm-8b:latest','qwen3-vl:4b-instruct','qwen3-vl:8b-thinking','nomic-embed-text:latest'])";
 await login(worker);await db.exec(online);await login(otherWorker);await db.exec(online);
 await login(alice);const chat=await scalar("insert into conversations(title) values('Node vision') returning id");
 const second=await scalar("insert into conversations(title) values('Other chat') returning id");
 const addFile=async(c)=>{const a=await scalar("insert into attachments(name,bytes,conversation_id) values('fixture.jpg',14,$1) returning id",[c]);await db.query('insert into conversation_attachments(conversation_id,attachment_id) values($1,$2)',[c,a]);await db.query("insert into storage.objects values('workspace-files',$1)",[alice+'/'+a]);return a;};
 const img=await addFile(chat),other=await addFile(second),key=crypto.randomUUID();
 const submit=(image,request=key)=>scalar("select node_submit('chat',$1,'qwen3-vl:4b-instruct','Extract text','fast','{}',$2,$3)",[chat,request,image]);
 await assert.rejects(submit(other));const job=await submit(img);await assert.rejects(submit(img));
 await db.exec("insert into user_preferences(memory_enabled,personalize_enabled) values(true,true); insert into memories(content) values('private shipment number')");
 const directSlot=await scalar("select direct_acquire_slot('chat',null,45,12)");assert.ok(directSlot);
 await login(bob);await assert.rejects(submit(img,crypto.randomUUID()));await assert.rejects(db.exec('select node_worker_claim()'));
 await login(otherWorker);assert.equal(await scalar('select node_worker_claim()'),null);assert.equal(await scalar('select worker_file_allowed($1)',[alice+'/'+img]),false);
 await login(worker);assert.equal(await scalar('select worker_claim()'),null);assert.equal(await scalar('select node_worker_claim()'),null);assert.equal(await scalar('select worker_file_allowed($1)',[alice+'/'+img]),false);
 await login(alice);await db.query("select direct_release_slot($1,'test')",[directSlot]);
 await login(worker);const claim=await scalar('select node_worker_claim()');assert.equal(claim.id,job);assert.equal(claim.image.path,alice+'/'+img);
 assert.equal(await scalar('select worker_file_allowed($1)',[alice+'/'+img]),true);assert.equal(await scalar('select worker_file_allowed($1)',[alice+'/'+other]),false);assert.equal(await scalar('select count(*)::int from storage.objects'),1);
 await assert.rejects(db.query("select node_worker_progress($1,$2,$3,'wrong')",[job,crypto.randomUUID(),claim.slot]));
 await db.query("select node_worker_progress($1,$2,$3,'60')",[job,claim.lease,claim.slot]);
 assert.equal(await scalar("select content from node_worker_context($1,$2,$3,'private',null)",[job,claim.lease,claim.slot]),'private shipment number');
 await login(alice);assert.equal(await scalar("select direct_acquire_slot('chat',null,45,12)"),null);
 await login(otherWorker);await assert.rejects(db.query("select node_worker_progress($1,$2,$3,'wrong')",[job,claim.lease,claim.slot]));
 await login(worker);const saved=await scalar("select node_worker_complete($1,$2,$3,'60',jsonb_build_object('total_ms',123),true,null)",[job,claim.lease,claim.slot]);assert.ok(saved);assert.equal(await scalar('select worker_file_allowed($1)',[alice+'/'+img]),false);
 await assert.rejects(db.query("select node_worker_complete($1,$2,$3,'duplicate','{}',true,null)",[job,claim.lease,claim.slot]));
 await login(alice);assert.equal(await scalar("select content from messages where id=$1",[saved]),'60');assert.equal(await scalar("select metadata->>'execution' from messages where id=$1",[saved]),'node');
 const retry=await scalar("select node_submit('retry',$1,'qwen3-vl:4b-instruct',null,'fast','{}',$2,$3)",[chat,crypto.randomUUID(),img]);
 await login(worker);const rc=await scalar('select node_worker_claim()');assert.equal(rc.id,retry);assert.equal(rc.image.path,alice+'/'+img);
 await login(alice);await db.query('select workspace_cancel($1)',[retry]);
 await login(worker);assert.equal(await scalar('select worker_file_allowed($1)',[alice+'/'+img]),false);await assert.rejects(db.query("select node_worker_progress($1,$2,$3,'late')",[retry,rc.lease,rc.slot]));await db.query("select direct_release_slot($1,'test')",[rc.slot]);
 await login(bob);assert.equal(await scalar('select count(*)::int from messages'),0);
 }finally{await db.close();}
});
