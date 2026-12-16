-- Additive migration for worker-free direct Ollama execution in the Edge Function.
-- Preserves all existing user data and keeps optional worker_* functions intact.

alter table public.generation_jobs alter column provider_id drop not null;

alter table public.generation_jobs
  add column if not exists mode text not null default 'standard'
  check (mode in ('fast', 'standard', 'deep'));

alter table public.usage_logs
  add column if not exists mode text not null default 'standard'
  check (mode in ('fast', 'standard', 'deep'));

create unique index if not exists one_active_direct_inference
  on public.generation_jobs ((1))
  where provider_id is null and status = 'running';

create or replace function workspace_private.claimed_direct(
  p_owner_id uuid,
  p_job uuid,
  p_ticket uuid
) returns public.generation_jobs
language plpgsql
set search_path = ''
as $$
declare
  v_job public.generation_jobs;
begin
  select g.*
    into strict v_job
    from public.generation_jobs g
   where g.id = p_job
     and g.owner_id = p_owner_id
     and g.provider_id is null
     and g.lease = p_ticket
     and g.status = 'running'
     and g.expires_at > clock_timestamp()
   for update;
  return v_job;
end $$;

create function public.backend_job_start(
  p_owner_id uuid,
  p_kind text,
  p_conversation uuid,
  p_selected_model text,
  p_mode text default 'standard',
  p_prompt text default null,
  p_attachment uuid default null,
  p_lease_seconds integer default 45
) returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  v_doc uuid;
  v_last public.messages;
  v_job public.generation_jobs;
  v_ctx jsonb;
  v_file jsonb;
  v_summary text;
  v_has_knowledge boolean;
  v_lease_secs integer := greatest(15, least(coalesce(p_lease_seconds, 45), 180));
begin
  if p_owner_id is null
     or p_kind not in ('chat', 'retry', 'summary', 'document')
     or p_mode not in ('fast', 'standard', 'deep') then
    raise exception 'Invalid request';
  end if;

  if p_selected_model is null or length(trim(p_selected_model)) not between 1 and 256 then
    raise exception 'Invalid model';
  end if;

  -- Serialize per-owner quota checks and rate limiting.
  perform pg_advisory_xact_lock(hashtextextended(p_owner_id::text, 0));

  if (select count(*) from public.generation_jobs
       where owner_id = p_owner_id
         and created_at > now() - interval '1 hour') >= 60 then
    raise exception 'Hourly job limit reached';
  end if;

  if (select count(*) from public.generation_jobs
       where owner_id = p_owner_id
         and created_at > now() - interval '1 minute') >= 12 then
    raise exception 'Rate limit exceeded';
  end if;

  -- Enforce bounded global concurrency = 1 for direct Ollama inference.
  perform pg_advisory_xact_lock(99887766);

  update public.generation_jobs
     set status = 'failed', lease = null
   where provider_id is null
     and status = 'running'
     and expires_at < clock_timestamp();

  if exists (
    select 1 from public.generation_jobs
     where provider_id is null and status = 'running'
  ) then
    raise exception 'Inference busy';
  end if;

  if p_kind = 'document' then
    if not exists (
      select 1 from public.attachments
       where id = p_attachment and owner_id = p_owner_id
    ) then
      raise exception 'Attachment unavailable';
    end if;
    insert into public.documents(owner_id, attachment_id)
    values (p_owner_id, p_attachment)
    returning id into v_doc;
  else
    perform 1 from public.conversations
     where id = p_conversation and owner_id = p_owner_id
     for update;
    if not found then
      raise exception 'Conversation unavailable';
    end if;

    if p_kind = 'chat' then
      if p_prompt is null or length(trim(p_prompt)) not between 1 and 12000 then
        raise exception 'Invalid message';
      end if;
      insert into public.messages(owner_id, conversation_id, role, content)
      values (p_owner_id, p_conversation, 'user', p_prompt);

      update public.conversations
         set updated_at = now(),
             title = case
               when title = 'New chat' then left(trim(p_prompt), 64)
               else title
             end
       where id = p_conversation;
    else
      select *
        into strict v_last
        from public.messages
       where conversation_id = p_conversation
         and owner_id = p_owner_id
       order by created_at desc, id desc
       limit 1;
    end if;
  end if;

  insert into public.generation_jobs(
    owner_id, provider_id, conversation_id, document_id, target_id,
    model, mode, kind, status, attempt, lease, expires_at
  ) values (
    p_owner_id,
    null,
    p_conversation,
    v_doc,
    case when p_kind = 'retry' and v_last.role = 'assistant' then v_last.id else null end,
    trim(p_selected_model),
    p_mode,
    p_kind,
    'running',
    1,
    gen_random_uuid(),
    clock_timestamp() + make_interval(secs => v_lease_secs)
  )
  returning * into v_job;

  insert into public.audit_logs(owner_id, action)
  values (p_owner_id, 'submit.' || p_kind);

  select jsonb_agg(jsonb_build_object('role', h.role, 'content', h.content) order by h.created_at, h.id)
    into v_ctx
    from (
      select role, content, created_at, id
        from public.messages
       where conversation_id = v_job.conversation_id
         and owner_id = p_owner_id
         and id is distinct from v_job.target_id
       order by created_at desc, id desc
       limit 24
    ) h;

  select jsonb_build_object('name', a.name, 'path', a.owner_id::text || '/' || a.id::text)
    into v_file
    from public.attachments a
    join public.documents d on a.id = d.attachment_id
   where d.id = v_job.document_id
     and a.owner_id = p_owner_id;

  select left(c.summary, 4000)
    into v_summary
    from public.conversations c
   where c.id = v_job.conversation_id
     and c.owner_id = p_owner_id;

  v_has_knowledge := exists (
    select 1 from public.document_chunks c where c.owner_id = p_owner_id limit 1
  ) or exists (
    select 1 from public.memories m
    join public.user_preferences p on p.owner_id = m.owner_id
   where m.owner_id = p_owner_id and p.memory_enabled
   limit 1
  );

  return jsonb_build_object(
    'id', v_job.id,
    'lease', v_job.lease,
    'kind', v_job.kind,
    'model', v_job.model,
    'mode', v_job.mode,
    'messages', coalesce(v_ctx, '[]'::jsonb),
    'file', v_file,
    'summary', v_summary,
    'has_knowledge', v_has_knowledge
  );
end $$;

create function public.backend_job_heartbeat(
  p_owner_id uuid,
  p_job uuid,
  p_ticket uuid,
  p_delta text default '',
  p_lease_seconds integer default 45
) returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  v_job public.generation_jobs;
  v_lease_secs integer := greatest(15, least(coalesce(p_lease_seconds, 45), 180));
begin
  select *
    into v_job
    from public.generation_jobs
   where id = p_job
     and owner_id = p_owner_id
     and provider_id is null
   for update;

  if not found then
    return jsonb_build_object('active', false, 'status', 'missing');
  end if;

  if v_job.status <> 'running' or v_job.lease is distinct from p_ticket then
    return jsonb_build_object('active', false, 'status', v_job.status);
  end if;

  update public.generation_jobs
     set expires_at = clock_timestamp() + make_interval(secs => v_lease_secs)
   where id = v_job.id;

  if p_delta is not null and p_delta <> '' then
    insert into public.generation_events(owner_id, job_id, attempt, delta)
    values (v_job.owner_id, v_job.id, v_job.attempt, p_delta);
  end if;

  return jsonb_build_object('active', true, 'status', 'running');
end $$;

create function public.backend_job_finish(
  p_owner_id uuid,
  p_job uuid,
  p_ticket uuid,
  p_answer text,
  p_metrics jsonb,
  p_outcome text,
  p_chunks jsonb default '[]'::jsonb
) returns void
language plpgsql
security definer
set search_path = ''
as $$
declare
  v_job public.generation_jobs;
begin
  if p_outcome not in ('done', 'failed', 'cancelled') then
    raise exception 'Invalid outcome';
  end if;

  select *
    into strict v_job
    from public.generation_jobs
   where id = p_job
     and owner_id = p_owner_id
     and provider_id is null
   for update;

  if v_job.status = 'cancelled' then
    return;
  end if;

  if v_job.status <> 'running' or v_job.lease is distinct from p_ticket then
    raise exception 'Invalid job lease';
  end if;

  if p_outcome = 'done' then
    if length(coalesce(p_answer, '')) > 131072 or pg_column_size(coalesce(p_metrics, '{}'::jsonb)) > 4096 then
      raise exception 'Result limit';
    end if;

    if v_job.kind = 'document' then
      if jsonb_array_length(p_chunks) not between 1 and 256 then
        raise exception 'Chunk limit';
      end if;
      insert into public.document_chunks(owner_id, document_id, ordinal, content, embedding, embedding_model)
      select v_job.owner_id,
             v_job.document_id,
             ord,
             x->>'text',
             (x->>'vector')::extensions.vector,
             x->>'model'
        from jsonb_array_elements(p_chunks) with ordinality as a(x, ord);
    elsif v_job.kind = 'summary' then
      update public.conversations
         set summary = p_answer
       where id = v_job.conversation_id
         and owner_id = v_job.owner_id;
    elsif v_job.target_id is not null then
      insert into public.message_revisions(owner_id, message_id, content)
      select owner_id, id, content
        from public.messages
       where id = v_job.target_id
         and owner_id = v_job.owner_id;

      update public.messages
         set content = p_answer
       where id = v_job.target_id
         and owner_id = v_job.owner_id;
    else
      insert into public.messages(owner_id, conversation_id, role, content)
      values (v_job.owner_id, v_job.conversation_id, 'assistant', p_answer);
    end if;

    update public.documents
       set status = 'ready'
     where id = v_job.document_id
       and owner_id = v_job.owner_id;

    update public.conversations
       set updated_at = now()
     where id = v_job.conversation_id
       and owner_id = v_job.owner_id;

    update public.generation_jobs
       set status = 'done', lease = null
     where id = v_job.id;

    insert into public.usage_logs(job_id, owner_id, model, mode, metrics)
    values (v_job.id, v_job.owner_id, v_job.model, v_job.mode, coalesce(p_metrics, '{}'::jsonb));
  else
    update public.documents
       set status = 'failed'
     where id = v_job.document_id
       and owner_id = v_job.owner_id;

    update public.generation_jobs
       set status = p_outcome, lease = null
     where id = v_job.id;
  end if;
end $$;

create function public.backend_context(
  p_owner_id uuid,
  p_job uuid,
  p_ticket uuid,
  p_query_text text,
  p_query_vector extensions.vector,
  p_version text
) returns table(content text)
language plpgsql
security definer
set search_path = ''
as $$
declare
  v_job public.generation_jobs := workspace_private.claimed_direct(p_owner_id, p_job, p_ticket);
  v_query text := coalesce(p_query_text, '');
begin
  return query
  select x.content
    from (
      select c.content, c.embedding, c.embedding_model
        from public.document_chunks c
       where c.owner_id = v_job.owner_id
      union all
      select m.content, m.embedding, m.embedding_model
        from public.memories m
        join public.user_preferences p on p.owner_id = m.owner_id
       where m.owner_id = v_job.owner_id
         and p.memory_enabled
    ) x
   where (
           x.embedding is not null
           and x.embedding_model = p_version
           and p_query_vector is not null
         )
      or (
           v_query <> ''
           and to_tsvector('simple', x.content) @@ plainto_tsquery('simple', v_query)
         )
   order by (
     case
       when v_query <> '' then ts_rank(to_tsvector('simple', x.content), plainto_tsquery('simple', v_query))
       else 0
     end
     + case
         when x.embedding_model = p_version and p_query_vector is not null and x.embedding is not null
         then coalesce(1 - (x.embedding operator(extensions.<=>) p_query_vector), 0)
         else 0
       end
   ) desc
   limit 4;
end $$;

create function public.backend_memory_batch(
  p_owner_id uuid,
  p_version text
) returns table(id uuid, content text)
language sql
stable
security definer
set search_path = ''
as $$
  select m.id, m.content
    from public.memories m
    join public.user_preferences s on s.owner_id = m.owner_id
   where m.owner_id = p_owner_id
     and s.memory_enabled
     and (m.embedding is null or m.embedding_model is distinct from p_version)
   order by m.updated_at
   limit 4;
$$;

create function public.backend_memory_index(
  p_owner_id uuid,
  p_memory uuid,
  p_original text,
  p_version text,
  p_embedding extensions.vector
) returns void
language sql
security definer
set search_path = ''
as $$
  update public.memories m
     set embedding = p_embedding,
         embedding_model = p_version
    from public.user_preferences s
   where m.id = p_memory
     and m.owner_id = p_owner_id
     and m.content = p_original
     and s.owner_id = p_owner_id
     and s.memory_enabled;
$$;

do $$
declare
  f regprocedure;
begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and proname like 'backend\_%' escape '\'
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to service_role', f);
  end loop;
end $$;
