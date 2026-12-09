create function public.workspace_submit(kind text, conversation uuid, selected_model text, prompt text default null, attachment uuid default null)
returns uuid language plpgsql security definer set search_path='' as $$
declare u uuid=auth.uid(); worker uuid; doc uuid; job uuid; last_turn public.messages;
begin
 if u is null or kind not in ('chat','retry','summary','document') then raise exception 'Invalid request'; end if;
 perform pg_advisory_xact_lock(hashtextextended(u::text,0));
 if (select count(*) from public.generation_jobs where owner_id=u and created_at>now()-interval '1 hour')>=60 then raise exception 'Hourly job limit reached'; end if;
 select m.provider_id into strict worker from public.ai_models m join public.model_providers p on p.id=m.provider_id
 where m.owner_id=u and m.name=selected_model and p.last_seen>now()-interval '2 minutes' order by p.last_seen desc limit 1;
 if kind='document' then
  if not exists(select from public.attachments where id=attachment and owner_id=u) then raise exception 'Attachment unavailable'; end if;
  insert into public.documents(owner_id,attachment_id) values(u,attachment) returning id into doc;
 else
  perform 1 from public.conversations where id=conversation and owner_id=u for update;
  if not found then raise exception 'Conversation unavailable'; end if;
  if kind='chat' then
   if prompt is null or length(trim(prompt)) not between 1 and 12000 then raise exception 'Invalid message'; end if;
   insert into public.messages(owner_id,conversation_id,role,content) values(u,conversation,'user',prompt);
   update public.conversations set updated_at=now(),title=case when title='New chat' then left(prompt,64) else title end where id=conversation;
  else
   select * into strict last_turn from public.messages where conversation_id=conversation order by created_at desc,id desc limit 1;
  end if;
 end if;
 insert into public.generation_jobs(owner_id,provider_id,conversation_id,document_id,target_id,model,kind)
 values(u,worker,conversation,doc,case when kind='retry' and last_turn.role='assistant' then last_turn.id end,selected_model,kind) returning id into job;
 insert into public.audit_logs(owner_id,action) values(u,'submit.'||kind);
 return job;
end $$;
create function public.workspace_cancel(job uuid) returns void language sql security definer set search_path='' as $$
 update public.generation_jobs set status='cancelled',lease=null where id=job and owner_id=auth.uid() and status in ('queued','running')
$$;
create function public.workspace_fork(conversation uuid,before_id uuid) returns uuid language plpgsql security definer set search_path='' as $$
declare turn public.messages; fork uuid;
begin
 select * into strict turn from public.messages where id=before_id and conversation_id=conversation and owner_id=auth.uid() and role='user';
 insert into public.conversations(owner_id,title,project_id) select owner_id,left(title,88)||' (revision)',project_id from public.conversations where id=conversation returning id into fork;
 insert into public.messages(owner_id,conversation_id,role,content,created_at)
 select owner_id,fork,role,content,created_at from public.messages where conversation_id=conversation and (created_at,id)<(turn.created_at,turn.id) order by created_at,id;
 return fork;
end $$;
create function public.worker_online(models text[]) returns void language plpgsql security definer set search_path='' as $$
declare p public.model_providers;
begin
 if cardinality(models)>128 then raise exception 'Model limit'; end if;
 update public.model_providers set last_seen=clock_timestamp() where worker_uid=auth.uid() returning * into strict p;
 delete from public.ai_models where provider_id=p.id and not(name=any(models));
 insert into public.ai_models(owner_id,provider_id,name) select p.owner_id,p.id,unnest(models) on conflict do nothing;
end $$;
create function public.worker_claim() returns jsonb language plpgsql security definer set search_path='' as $$
declare p public.model_providers; j public.generation_jobs; ctx jsonb; file jsonb;
begin
 select * into strict p from public.model_providers where worker_uid=auth.uid();
 update public.generation_jobs set status='failed',lease=null where provider_id=p.id and status='running' and expires_at<clock_timestamp() and attempt>=3;
 select * into j from public.generation_jobs where provider_id=p.id and (status='queued' or (status='running' and expires_at<clock_timestamp()))
 order by created_at limit 1 for update skip locked;
 if not found then return null; end if;
 update public.generation_jobs set status='running',attempt=attempt+1,lease=gen_random_uuid(),expires_at=clock_timestamp()+interval '45 seconds'
 where id=j.id returning * into j;
 select jsonb_agg(jsonb_build_object('role',h.role,'content',h.content) order by h.created_at,h.id) into ctx from
 (select * from public.messages where conversation_id=j.conversation_id and id is distinct from j.target_id order by created_at desc,id desc limit 24) h;
 select jsonb_build_object('name',a.name,'path',a.owner_id::text||'/'||a.id::text) into file from public.attachments a join public.documents d on a.id=d.attachment_id where d.id=j.document_id;
 return jsonb_build_object('id',j.id,'lease',j.lease,'kind',j.kind,'model',j.model,'messages',coalesce(ctx,'[]'),'file',file,'summary',(select left(summary,4000) from public.conversations where id=j.conversation_id));
end $$;
-- Lock and fence every worker mutation against the current, unexpired claim.
create schema if not exists workspace_private;
revoke all on schema workspace_private from public,anon,authenticated;
create function workspace_private.claimed(job uuid,ticket uuid) returns public.generation_jobs language plpgsql set search_path='' as $$
declare j public.generation_jobs;
begin
 select g.* into strict j from public.generation_jobs g join public.model_providers p on p.id=g.provider_id
 where g.id=job and g.lease=ticket and g.status='running' and g.expires_at>clock_timestamp() and p.worker_uid=auth.uid() for update of g;
 return j;
end $$;
create function public.worker_progress(job uuid,ticket uuid,delta text default '') returns void language plpgsql security definer set search_path='' as $$
declare j public.generation_jobs=workspace_private.claimed(job,ticket);
begin
 update public.generation_jobs set expires_at=clock_timestamp()+interval '45 seconds' where id=j.id;
 update public.model_providers set last_seen=clock_timestamp() where id=j.provider_id;
 if delta<>'' then insert into public.generation_events(owner_id,job_id,attempt,delta) values(j.owner_id,j.id,j.attempt,delta); end if;
end $$;
create function public.worker_complete(job uuid,ticket uuid,answer text,metrics jsonb,success boolean,chunks jsonb default '[]') returns void
language plpgsql security definer set search_path='' as $$
declare j public.generation_jobs=workspace_private.claimed(job,ticket);
begin
 if length(answer)>131072 or pg_column_size(metrics)>4096 then raise exception 'Result limit'; end if;
 if success and j.kind='document' then
  if jsonb_array_length(chunks) not between 1 and 256 then raise exception 'Chunk limit'; end if;
  insert into public.document_chunks(owner_id,document_id,ordinal,content,embedding,embedding_model)
   select j.owner_id,j.document_id,ord,x->>'text',(x->>'vector')::extensions.vector,x->>'model' from jsonb_array_elements(chunks) with ordinality as a(x,ord);
 elsif success and j.kind='summary' then
  update public.conversations set summary=answer where id=j.conversation_id;
 elsif success and j.target_id is not null then
  insert into public.message_revisions(owner_id,message_id,content) select owner_id,id,content from public.messages where id=j.target_id;
  update public.messages set content=answer where id=j.target_id;
 elsif success then
  insert into public.messages(owner_id,conversation_id,role,content) values(j.owner_id,j.conversation_id,'assistant',answer);
 end if;
 update public.documents set status=case when success then 'ready' else 'failed' end where id=j.document_id;
 update public.conversations set updated_at=now() where id=j.conversation_id;
 update public.generation_jobs set status=case when success then 'done' else 'failed' end,lease=null where id=j.id;
 insert into public.usage_logs(job_id,owner_id,model,metrics) values(j.id,j.owner_id,j.model,metrics);
end $$;
create function public.worker_context(job uuid,ticket uuid,query_text text,query_vector extensions.vector,version text)
returns table(content text) language plpgsql security definer set search_path='' as $$
declare j public.generation_jobs=workspace_private.claimed(job,ticket);
begin
 return query select x.content from (
 select c.content,c.embedding,c.embedding_model from public.document_chunks c where c.owner_id=j.owner_id
 union all select m.content,m.embedding,m.embedding_model from public.memories m join public.user_preferences p using(owner_id) where m.owner_id=j.owner_id and p.memory_enabled
 ) x where (x.embedding is not null and x.embedding_model=version and query_vector is not null) or to_tsvector('simple',x.content) @@ plainto_tsquery('simple',query_text)
 order by (ts_rank(to_tsvector('simple',x.content),plainto_tsquery('simple',query_text)) +
 case when x.embedding_model=version then coalesce(1-(x.embedding operator(extensions.<=>) query_vector),0) else 0 end) desc limit 4;
end $$;
create function public.worker_file_allowed(object_name text) returns boolean language sql stable security definer set search_path='' as $$
 select exists(select from public.generation_jobs j join public.model_providers p on p.id=j.provider_id join public.documents d on d.id=j.document_id
 where p.worker_uid=auth.uid() and j.status='running' and j.expires_at>now() and object_name=j.owner_id::text||'/'||d.attachment_id::text)
$$;
create policy workspace_worker_read on storage.objects for select to authenticated using(bucket_id='workspace-files' and public.worker_file_allowed(name));
do $$ declare f regprocedure; begin
 for f in select oid::regprocedure from pg_proc where pronamespace='public'::regnamespace and (proname like 'worker_%' or proname like 'workspace_%') loop
 execute format('revoke all on function %s from public,anon,authenticated',f);
 execute format('grant execute on function %s to authenticated',f);
 end loop;
end $$;
