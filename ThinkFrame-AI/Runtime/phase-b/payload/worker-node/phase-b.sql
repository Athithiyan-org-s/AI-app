-- TFM Node connector pilot. Apply through a new local Supabase migration only.
-- Existing direct and legacy worker jobs keep their original contracts.
alter table public.model_providers add column if not exists node_ready_at timestamptz;
alter table public.generation_jobs add column if not exists node_job boolean not null default false;
alter table public.generation_jobs add column if not exists node_image_id uuid;

-- This private helper returns a file only if the job snapshot still has a same-owner,
-- same-conversation attachment/link. No caller-supplied storage path is accepted.
create function workspace_private.node_image(j public.generation_jobs) returns jsonb
language sql stable set search_path='' as $$
 select jsonb_build_object('path', a.owner_id::text || '/' || a.id::text, 'bytes', a.bytes)
 from public.attachments a join public.conversation_attachments ca
 on ca.attachment_id=a.id and ca.owner_id=a.owner_id and ca.conversation_id=j.conversation_id
 where a.id=j.node_image_id and a.owner_id=j.owner_id and a.conversation_id=j.conversation_id
 and a.bytes between 1 and 1048576
$$;

-- Existing private bucket policy calls this function. Preserve the document branch;
-- add vision reads exclusively for a currently leased job on the paired worker.
create or replace function public.worker_file_allowed(object_name text) returns boolean
language sql stable security definer set search_path='' as $$
 select exists(select from public.generation_jobs j join public.model_providers p on p.id=j.provider_id
 join public.documents d on d.id=j.document_id
 where p.worker_uid=auth.uid() and j.status='running' and j.expires_at>now()
 and object_name=j.owner_id::text||'/'||d.attachment_id::text)
 or exists(select from public.generation_jobs j join public.model_providers p on p.id=j.provider_id
 where p.worker_uid=auth.uid() and j.node_job and j.execution_mode='worker' and j.status='running'
 and j.lease is not null and j.expires_at>now() and j.model in ('qwen3-vl:4b-instruct','qwen3-vl:8b-thinking')
 and object_name=(workspace_private.node_image(j)->>'path'))
$$;

create function public.node_worker_online(models text[]) returns void
language plpgsql security definer set search_path='' as $$
begin
 if models is null or cardinality(models) not between 1 and 4 or exists(
 select 1 from unnest(models) m where m is null or m not in ('tfm-8b:latest','qwen3-vl:4b-instruct','qwen3-vl:8b-thinking','nomic-embed-text:latest')) then
 raise exception 'Invalid Node models'; end if;
 perform public.worker_online(models);
 update public.model_providers set node_ready_at=clock_timestamp() where worker_uid=auth.uid();
end $$;

create function public.node_submit(p_kind text,p_conversation uuid,p_model text,p_prompt text,p_mode text,
 p_routing_meta jsonb default '{}'::jsonb,p_idempotency_key uuid default null,p_image uuid default null)
returns uuid language plpgsql security definer set search_path='' as $$
declare u uuid=auth.uid(); provider uuid; last_turn public.messages; last_user public.messages; new_job uuid; saved text;
 marker constant text := E'\\n\\n\\[TFM_IMAGE:([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\\]$';
 matched text[];
begin
 if u is null or p_kind is null or p_mode is null or p_kind not in ('chat','retry') or p_mode not in ('fast','standard','deep') then raise exception 'Invalid request'; end if;
 if p_model is null or p_model not in ('tfm-8b:latest','qwen3-vl:4b-instruct','qwen3-vl:8b-thinking') or pg_column_size(coalesce(p_routing_meta,'{}'))>2048 then raise exception 'Invalid model or metadata'; end if;
 if (p_image is null and p_model <> 'tfm-8b:latest') or (p_image is not null and p_model='tfm-8b:latest') or (p_model='qwen3-vl:4b-instruct' and p_mode<>'fast') then raise exception 'Invalid model'; end if;
 perform pg_advisory_xact_lock(hashtextextended(u::text,0));
 if p_idempotency_key is not null and exists(select from public.generation_jobs where owner_id=u and idempotency_key=p_idempotency_key) then raise exception 'Duplicate request'; end if;
 if (select count(*) from public.generation_jobs where owner_id=u and created_at>now()-interval '1 hour')>=60 then raise exception 'Hourly job limit reached'; end if;
 if (select count(*) from public.audit_logs where owner_id=u and action in ('submit.chat','submit.retry','submit.continue','submit.summary','submit.document','direct.embed','direct.temp_chat') and created_at>now()-interval '1 minute')>=12 then raise exception 'Rate limit exceeded'; end if;
 perform 1 from public.conversations where id=p_conversation and owner_id=u for update;
 if not found then raise exception 'Conversation unavailable'; end if;
 if p_kind='chat' then
  if p_prompt is null or length(trim(p_prompt)) not between 1 and 4000 or p_prompt ~* '\[TFM_IMAGE:' then raise exception 'Invalid message'; end if;
  saved:=p_prompt;
 else
  select * into strict last_turn from public.messages where owner_id=u and conversation_id=p_conversation order by created_at desc,id desc limit 1;
  select * into strict last_user from public.messages where owner_id=u and conversation_id=p_conversation and role='user' order by created_at desc,id desc limit 1;
  matched:=regexp_match(last_user.content,marker,'i');
  if (case when matched is null then null else matched[1]::uuid end) is distinct from p_image then raise exception 'Attachment unavailable'; end if;
  saved:=regexp_replace(last_user.content,marker,'','i');
 end if;
 if length(trim(saved)) not between 1 and 4000 then raise exception 'Invalid message'; end if;
 if p_image is not null then
  if length(saved)>2000 or not exists(select from public.attachments a join public.conversation_attachments ca on ca.attachment_id=a.id and ca.owner_id=a.owner_id and ca.conversation_id=p_conversation where a.id=p_image and a.owner_id=u and a.conversation_id=p_conversation and a.bytes between 1 and 1048576) then raise exception 'Attachment unavailable'; end if;
 end if;
 select m.provider_id into provider from public.ai_models m join public.model_providers p on p.id=m.provider_id
 where m.owner_id=u and m.name=p_model and p.node_ready_at>clock_timestamp()-interval '90 seconds'
 order by p.node_ready_at desc limit 1;
 if provider is null then raise exception 'Node worker offline'; end if;
 if p_kind='chat' then
  insert into public.messages(owner_id,conversation_id,role,content) values(u,p_conversation,'user',saved||case when p_image is not null then E'\n\n[TFM_IMAGE:'||p_image::text||']' else '' end);
  update public.conversations set updated_at=now(),title=case when title='New chat' then left(saved,64) else title end where id=p_conversation and owner_id=u;
 end if;
 insert into public.generation_jobs(owner_id,provider_id,conversation_id,target_id,model,mode,response_mode,routing_meta,kind,execution_mode,idempotency_key,node_job,node_image_id)
 values(u,provider,p_conversation,case when p_kind='retry' and last_turn.role='assistant' then last_turn.id end,p_model,p_mode,p_mode,coalesce(p_routing_meta,'{}'),p_kind,'worker',p_idempotency_key,true,p_image) returning id into new_job;
 insert into public.audit_logs(owner_id,action) values(u,'submit.'||p_kind);
 return new_job;
end $$;

create function public.node_worker_claim() returns jsonb
language plpgsql security definer set search_path='' as $$
declare p public.model_providers; j public.generation_jobs; ctx jsonb; slot uuid; image jsonb;
begin
 select * into strict p from public.model_providers where worker_uid=auth.uid() and node_ready_at>clock_timestamp()-interval '90 seconds';
 -- Fail exhausted jobs, and leave other provider/legacy jobs alone.
 update public.generation_jobs set status='failed',lease=null,error_code='lease_expired',termination_reason='lease_expired'
 where provider_id=p.id and node_job and status='running' and expires_at<clock_timestamp() and attempt>=3;
 select * into j from public.generation_jobs where provider_id=p.id and node_job and execution_mode='worker'
 and (status='queued' or (status='running' and expires_at<clock_timestamp()))
 order by created_at,id limit 1 for update skip locked;
 if not found then return null; end if;
 -- Reuse the existing global inference slot, with the worker JWT as its owner.
 slot:=public.direct_acquire_slot(j.kind,j.id,45,12);
 if slot is null then return null; end if;
 update public.generation_jobs set status='running',attempt=attempt+1,lease=gen_random_uuid(),expires_at=clock_timestamp()+interval '45 seconds'
 where id=j.id returning * into j;
 select jsonb_agg(jsonb_build_object('role',h.role,'content',h.content) order by h.created_at,h.id) into ctx from
 (select * from public.messages where owner_id=j.owner_id and conversation_id=j.conversation_id and id is distinct from j.target_id order by created_at desc,id desc limit 24) h;
 image:=workspace_private.node_image(j);
 return jsonb_build_object('id',j.id,'lease',j.lease,'slot',slot,'kind',j.kind,'model',j.model,'mode',j.response_mode,'messages',coalesce(ctx,'[]'),
 'image',image,'needs_image',j.node_image_id is not null,'summary',(select left(summary,1500) from public.conversations where id=j.conversation_id and owner_id=j.owner_id),
 'has_knowledge',exists(select from public.document_chunks where owner_id=j.owner_id) or exists(select from public.memories m join public.user_preferences pref using(owner_id) where m.owner_id=j.owner_id and pref.memory_enabled and pref.personalize_enabled));
end $$;

create function workspace_private.node_claimed(p_job uuid,p_ticket uuid,p_slot uuid) returns public.generation_jobs
language plpgsql set search_path='' as $$
declare j public.generation_jobs=workspace_private.claimed(p_job,p_ticket);
begin
 if not j.node_job or j.execution_mode<>'worker' or not exists(select from workspace_private.inference_slots s where s.id=1 and s.ticket=p_slot and s.owner_id=auth.uid() and s.job_id=j.id and s.expires_at>clock_timestamp() and s.state='active') then raise exception 'Node lease unavailable'; end if;
 return j;
end $$;

create function public.node_worker_progress(p_job uuid,p_ticket uuid,p_slot uuid,p_delta text default '') returns void
language plpgsql security definer set search_path='' as $$
declare j public.generation_jobs=workspace_private.node_claimed(p_job,p_ticket,p_slot);
begin
 if length(p_delta)>131072 then raise exception 'Delta limit'; end if;
 perform public.worker_progress(j.id,p_ticket,p_delta);
 if not public.direct_renew_slot(p_slot,45) then raise exception 'Node slot lost'; end if;
 update public.model_providers set node_ready_at=clock_timestamp() where id=j.provider_id and worker_uid=auth.uid();
end $$;

-- A bounded retrieval query with the same owner and personalization rules as direct_context.
create function public.node_worker_context(p_job uuid,p_ticket uuid,p_slot uuid,p_query text,p_vector text default null)
returns table(content text) language plpgsql security definer set search_path='' as $$
declare j public.generation_jobs=workspace_private.node_claimed(p_job,p_ticket,p_slot); v extensions.vector(768);
begin
 if length(p_query)>3000 then raise exception 'Query limit'; end if;
 if p_vector is not null then v:=p_vector::extensions.vector(768); end if;
 return query select left(x.body,1200) from (
 select c.content as body,c.embedding,c.embedding_model from public.document_chunks c where c.owner_id=j.owner_id
 union all select m.content,m.embedding,m.embedding_model from public.memories m join public.user_preferences pref using(owner_id)
 where m.owner_id=j.owner_id and pref.memory_enabled and pref.personalize_enabled
 ) x where (v is not null and x.embedding is not null and x.embedding_model='nomic-embed-text:latest') or to_tsvector('simple',x.body) @@ plainto_tsquery('simple',p_query)
 or (length(trim(p_query))>=3 and position(lower(left(p_query,80)) in lower(x.body))>0)
 order by ts_rank(to_tsvector('simple',x.body),plainto_tsquery('simple',p_query)) + case when v is not null and x.embedding_model='nomic-embed-text:latest' then coalesce(1-(x.embedding operator(extensions.<=>) v),0) else 0 end desc limit 4;
end $$;

create function public.node_worker_complete(p_job uuid,p_ticket uuid,p_slot uuid,p_answer text,p_metrics jsonb,p_success boolean,p_error text default null)
returns uuid language plpgsql security definer set search_path='' as $$
declare j public.generation_jobs=workspace_private.node_claimed(p_job,p_ticket,p_slot); saved uuid; m jsonb=coalesce(p_metrics,'{}');
begin
 if p_success is null or p_answer is null or length(p_answer)>131072 or pg_column_size(m)>4096 or (p_success and length(trim(p_answer))=0) then raise exception 'Result limit'; end if;
 m:=m||jsonb_build_object('model',j.model,'mode',j.response_mode,'execution','node','interrupted',not p_success,'termination_reason',case when p_success then 'completed' else left(coalesce(p_error,'inference_error'),64) end);
 if length(trim(p_answer))>0 then
  if j.target_id is not null then
   insert into public.message_revisions(owner_id,message_id,content) select owner_id,id,content from public.messages where id=j.target_id and owner_id=j.owner_id;
   update public.messages set content=p_answer,metadata=m where id=j.target_id and owner_id=j.owner_id returning id into saved;
  else
   insert into public.messages(owner_id,conversation_id,role,content,metadata) values(j.owner_id,j.conversation_id,'assistant',p_answer,m) returning id into saved;
  end if;
 end if;
 update public.conversations set updated_at=now() where id=j.conversation_id and owner_id=j.owner_id;
 update public.generation_jobs set status=case when p_success then 'done' else 'failed' end,lease=null,error_code=case when p_success then null else left(coalesce(p_error,'inference_error'),64) end,done_reason=left(m->>'done_reason',64),termination_reason=left(m->>'termination_reason',64) where id=j.id;
 insert into public.usage_logs(job_id,owner_id,model,mode,metrics) values(j.id,j.owner_id,j.model,j.response_mode,m);
 perform public.direct_release_slot(p_slot,'node_completed');
 return saved;
end $$;

-- Legacy Python workers must never claim Node jobs. Keep original behavior otherwise.
create or replace function public.worker_claim() returns jsonb language plpgsql security definer set search_path='' as $$
declare p public.model_providers; j public.generation_jobs; ctx jsonb; file jsonb;
begin
  select * into strict p from public.model_providers where worker_uid=auth.uid();
  update public.generation_jobs set status='failed',lease=null where provider_id=p.id and not node_job and status='running' and expires_at<clock_timestamp() and attempt>=3;
  select * into j from public.generation_jobs where provider_id=p.id and not node_job and (status='queued' or (status='running' and expires_at<clock_timestamp()))
  order by created_at limit 1 for update skip locked;
  if not found then return null; end if;
  update public.generation_jobs set status='running',attempt=attempt+1,lease=gen_random_uuid(),expires_at=clock_timestamp()+interval '45 seconds'
  where id=j.id returning * into j;
  select jsonb_agg(jsonb_build_object('role',h.role,'content',h.content) order by h.created_at,h.id) into ctx from
  (select * from public.messages where conversation_id=j.conversation_id and id is distinct from j.target_id order by created_at desc,id desc limit 24) h;
  select jsonb_build_object('name',a.name,'path',a.owner_id::text||'/'||a.id::text) into file from public.attachments a join public.documents d on a.id=d.attachment_id where d.id=j.document_id;
  return jsonb_build_object('id',j.id,'lease',j.lease,'kind',j.kind,'model',j.model,'mode',coalesce(j.response_mode,j.mode,'standard'),'messages',coalesce(ctx,'[]'),'file',file,'summary',(select left(summary,4000) from public.conversations where id=j.conversation_id));
end $$;

-- New public RPCs expose only authenticated, explicitly checked operations.
do $$ declare f regprocedure; begin
 for f in select oid::regprocedure from pg_proc where pronamespace='public'::regnamespace and proname in ('node_submit','node_worker_online','node_worker_claim','node_worker_progress','node_worker_context','node_worker_complete') loop
  execute format('revoke all on function %s from public,anon,authenticated',f);
  execute format('grant execute on function %s to authenticated',f);
 end loop;
end $$;
revoke all on function workspace_private.node_image(public.generation_jobs),workspace_private.node_claimed(uuid,uuid,uuid) from public,anon,authenticated;
