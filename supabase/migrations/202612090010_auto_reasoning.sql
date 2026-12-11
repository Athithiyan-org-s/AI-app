-- Automatic reasoning persistence & routing metadata for direct and optional worker jobs.

alter table public.generation_jobs
  add column if not exists routing_meta jsonb not null default '{}'::jsonb;

create or replace function public.direct_route_context(
  conversation uuid,
  kind text default 'chat'
) returns jsonb language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  ctx jsonb;
  prev_job jsonb;
  proj_name text;
  conv_summary text;
  has_knowledge boolean;
begin
  if u is null then raise exception 'Authentication required'; end if;

  if conversation is not null then
    perform 1 from public.conversations where id = conversation and owner_id = u;
    if not found then raise exception 'Conversation unavailable'; end if;

    select p.name, left(c.summary, 4000)
      into proj_name, conv_summary
      from public.conversations c
      left join public.projects p on p.id = c.project_id and p.owner_id = u
     where c.id = conversation and c.owner_id = u;

    select jsonb_agg(jsonb_build_object('role', h.role, 'content', h.content) order by h.created_at, h.id)
      into ctx
      from (
        select role, content, created_at, id
          from public.messages
         where conversation_id = conversation and owner_id = u
         order by created_at desc, id desc
         limit 12
      ) h;

    select jsonb_build_object(
      'id', g.id,
      'kind', g.kind,
      'status', g.status,
      'mode', coalesce(g.response_mode, g.mode, 'standard'),
      'error_code', g.error_code
    ) into prev_job
      from public.generation_jobs g
     where g.conversation_id = conversation and g.owner_id = u
     order by g.created_at desc
     limit 1;
  end if;

  has_knowledge := exists (select 1 from public.document_chunks c where c.owner_id = u)
    or exists (
      select 1 from public.memories m
      join public.user_preferences p using (owner_id)
      where m.owner_id = u and p.memory_enabled
    );

  return jsonb_build_object(
    'messages', coalesce(ctx, '[]'::jsonb),
    'project_name', proj_name,
    'summary', conv_summary,
    'has_knowledge', has_knowledge,
    'previous_job', prev_job
  );
end $$;

drop function if exists public.direct_submit(text, uuid, text, text, uuid, text);

create or replace function public.direct_submit(
  kind text,
  conversation uuid,
  selected_model text,
  prompt text default null,
  attachment uuid default null,
  mode text default 'standard',
  routing_meta jsonb default '{}'::jsonb
) returns jsonb language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  doc uuid;
  job_row public.generation_jobs;
  last_turn public.messages;
  ctx jsonb;
  file jsonb;
  has_vectors boolean;
  minute_count bigint;
begin
  if u is null or kind not in ('chat', 'retry', 'summary', 'document') then
    raise exception 'Invalid request';
  end if;
  if mode not in ('fast', 'standard', 'deep') then
    raise exception 'Invalid response mode';
  end if;
  if selected_model is null or length(trim(selected_model)) not between 1 and 256 then
    raise exception 'Invalid model';
  end if;
  if pg_column_size(coalesce(routing_meta, '{}'::jsonb)) > 2048 then
    raise exception 'Routing metadata limit';
  end if;

  perform pg_advisory_xact_lock(hashtextextended(u::text, 0));

  update public.generation_jobs g
     set status = 'failed', lease = null, error_code = 'expired'
   where g.provider_id is null
     and g.status = 'running'
     and (
       g.expires_at < clock_timestamp()
       or not exists (
         select 1 from workspace_private.inference_slots s
          where s.id = 1 and s.ticket is not null and s.expires_at > clock_timestamp()
            and s.job_id = g.id
       )
     );

  if (select count(*) from public.generation_jobs where owner_id = u and created_at > now() - interval '1 hour') >= 60 then
    raise exception 'Hourly job limit reached';
  end if;

  select count(*) into minute_count
    from public.audit_logs
   where owner_id = u and action in ('submit.chat','submit.retry','submit.summary','submit.document','direct.embed')
     and created_at > now() - interval '1 minute';
  if minute_count >= 12 then
    raise exception 'Rate limit exceeded';
  end if;

  if kind = 'document' then
    if not exists (select 1 from public.attachments where id = attachment and owner_id = u) then
      raise exception 'Attachment unavailable';
    end if;
    insert into public.documents(owner_id, attachment_id) values (u, attachment) returning id into doc;
  else
    perform 1 from public.conversations where id = conversation and owner_id = u for update;
    if not found then
      raise exception 'Conversation unavailable';
    end if;
    if kind = 'chat' then
      if prompt is null or length(trim(prompt)) not between 1 and 12000 then
        raise exception 'Invalid message';
      end if;
      insert into public.messages(owner_id, conversation_id, role, content) values (u, conversation, 'user', prompt);
      update public.conversations
         set updated_at = now(),
             title = case when title = 'New chat' then left(prompt, 64) else title end
       where id = conversation;
    else
      select * into strict last_turn
        from public.messages
       where conversation_id = conversation
       order by created_at desc, id desc
       limit 1;
    end if;
  end if;

  insert into public.generation_jobs(
    owner_id, provider_id, conversation_id, document_id, target_id,
    model, mode, response_mode, routing_meta, kind, status, attempt, lease, expires_at, execution_mode
  ) values (
    u, null, conversation, doc,
    case when kind = 'retry' and last_turn.role = 'assistant' then last_turn.id end,
    selected_model, mode, mode, coalesce(routing_meta, '{}'::jsonb), kind, 'running', 1, gen_random_uuid(),
    clock_timestamp() + interval '20 seconds', 'direct'
  ) returning * into job_row;

  insert into public.audit_logs(owner_id, action) values (u, 'submit.' || kind);

  select jsonb_agg(jsonb_build_object('role', h.role, 'content', h.content) order by h.created_at, h.id)
    into ctx
    from (
      select * from public.messages
       where conversation_id = job_row.conversation_id
         and id is distinct from job_row.target_id
       order by created_at desc, id desc
       limit 24
    ) h;

  select jsonb_build_object('name', a.name, 'path', a.owner_id::text || '/' || a.id::text)
    into file
    from public.attachments a
    join public.documents d on a.id = d.attachment_id
   where d.id = job_row.document_id;

  select (
    exists (select 1 from public.document_chunks c where c.owner_id = u)
    or exists (
      select 1 from public.memories m
      join public.user_preferences p using (owner_id)
      where m.owner_id = u and p.memory_enabled
    )
  ) into has_vectors;

  return jsonb_build_object(
    'id', job_row.id,
    'lease', job_row.lease,
    'kind', job_row.kind,
    'model', job_row.model,
    'mode', job_row.response_mode,
    'messages', coalesce(ctx, '[]'::jsonb),
    'file', file,
    'summary', (select left(summary, 4000) from public.conversations where id = job_row.conversation_id),
    'has_context', has_vectors,
    'has_embeddings', (
      exists (select 1 from public.document_chunks c where c.owner_id = u and c.embedding is not null)
      or exists (
        select 1 from public.memories m
        join public.user_preferences p using (owner_id)
        where m.owner_id = u and p.memory_enabled and m.embedding is not null
      )
    )
  );
end $$;

drop function if exists public.workspace_submit(text, uuid, text, text, uuid);

create or replace function public.workspace_submit(
  kind text,
  conversation uuid,
  selected_model text,
  prompt text default null,
  attachment uuid default null,
  mode text default 'standard',
  routing_meta jsonb default '{}'::jsonb
) returns uuid language plpgsql security definer set search_path='' as $$
declare u uuid=auth.uid(); worker uuid; doc uuid; job uuid; last_turn public.messages;
begin
  if u is null or kind not in ('chat','retry','summary','document') then raise exception 'Invalid request'; end if;
  if mode not in ('fast','standard','deep') then raise exception 'Invalid response mode'; end if;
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
  insert into public.generation_jobs(owner_id,provider_id,conversation_id,document_id,target_id,model,mode,response_mode,routing_meta,kind,execution_mode)
  values(u,worker,conversation,doc,case when kind='retry' and last_turn.role='assistant' then last_turn.id end,selected_model,mode,mode,coalesce(routing_meta,'{}'::jsonb),kind,'worker') returning id into job;
  insert into public.audit_logs(owner_id,action) values(u,'submit.'||kind);
  return job;
end $$;

create or replace function public.worker_claim() returns jsonb language plpgsql security definer set search_path='' as $$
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
  return jsonb_build_object('id',j.id,'lease',j.lease,'kind',j.kind,'model',j.model,'mode',coalesce(j.response_mode,j.mode,'standard'),'messages',coalesce(ctx,'[]'),'file',file,'summary',(select left(summary,4000) from public.conversations where id=j.conversation_id));
end $$;

do $$ declare f regprocedure; begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and (proname = 'direct_route_context' or proname = 'direct_submit' or proname = 'workspace_submit')
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to authenticated', f);
  end loop;
end $$;
