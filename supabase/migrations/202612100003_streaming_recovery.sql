-- Critical streaming reliability & inference recovery migration:
--   * generation_jobs.kind allows 'continue' + termination_reason / done_reason tracking
--   * workspace_private.inference_slots lifecycle state ('idle'|'active'|'cancelling') & timestamps
--   * safe slot acquisition waiting on cancelling unwind without permitting overlapping Ollama calls
--   * non-destructive workspace_cancel (marks cancelling with short unwind window instead of instant steal)
--   * owner-scoped direct_slot_status() for safe client retry coordination
--   * direct_submit('continue', ...) & direct_complete(...) retaining partial/continue revisions and artifact links

alter table public.generation_jobs
  add column if not exists done_reason text check (done_reason is null or length(done_reason) <= 64),
  add column if not exists termination_reason text check (termination_reason is null or length(termination_reason) <= 64);

do $$
declare c record;
begin
  for c in
    select conname
      from pg_constraint
     where conrelid = 'public.generation_jobs'::regclass
       and contype = 'c'
       and pg_get_constraintdef(oid) like '%kind%'
  loop
    execute format('alter table public.generation_jobs drop constraint %I', c.conname);
  end loop;
end $$;

alter table public.generation_jobs
  add constraint generation_jobs_kind_check
  check (kind in ('chat', 'retry', 'continue', 'summary', 'document'));

alter table workspace_private.inference_slots
  add column if not exists state text not null default 'idle' check (state in ('idle', 'active', 'cancelling')),
  add column if not exists acquired_at timestamptz,
  add column if not exists heartbeat_at timestamptz,
  add column if not exists cancel_requested_at timestamptz,
  add column if not exists last_released_at timestamptz,
  add column if not exists release_reason text;

-- Drop single-arg direct_release_slot first so we can cleanly add default p_reason parameter.
drop function if exists public.direct_release_slot(uuid);
drop function if exists public.direct_release_slot(uuid, text);

create or replace function public.direct_release_slot(
  slot_ticket uuid,
  p_reason text default 'completed'
) returns void language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
begin
  if u is null or slot_ticket is null then return; end if;
  update workspace_private.inference_slots
     set ticket = null,
         owner_id = null,
         job_id = null,
         kind = null,
         expires_at = null,
         cancel_requested_at = null,
         state = 'idle',
         last_released_at = clock_timestamp(),
         release_reason = left(coalesce(p_reason, 'completed'), 64)
   where id = 1
     and ticket = slot_ticket
     and owner_id = u;
end $$;

create or replace function public.direct_renew_slot(
  slot_ticket uuid,
  ttl_seconds integer default 60
) returns boolean language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
begin
  if u is null or slot_ticket is null then return false; end if;
  update workspace_private.inference_slots
     set expires_at = clock_timestamp() + make_interval(secs => greatest(5, least(ttl_seconds, 400))),
         heartbeat_at = clock_timestamp()
   where id = 1
     and ticket = slot_ticket
     and owner_id = u;
  return found;
end $$;

create or replace function public.direct_acquire_slot(
  slot_kind text,
  slot_job uuid default null,
  ttl_seconds integer default 60,
  max_per_minute integer default 12
) returns uuid language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  t uuid;
  recent_count bigint;
  cur workspace_private.inference_slots;
begin
  if u is null or slot_kind not in ('chat', 'retry', 'continue', 'summary', 'document', 'embed', 'temp_chat') then
    raise exception 'Invalid slot request';
  end if;
  perform pg_advisory_xact_lock(hashtextextended(u::text || ':rate', 0));
  if slot_kind in ('embed', 'temp_chat') then
    select count(*) into recent_count
      from public.audit_logs
     where owner_id = u
       and action in ('submit.chat','submit.retry','submit.continue','submit.summary','submit.document','direct.embed','direct.temp_chat')
       and created_at > now() - interval '1 minute';
    if recent_count >= max_per_minute then
      raise exception 'Rate limit exceeded';
    end if;
  end if;

  select * into cur from workspace_private.inference_slots where id = 1 for update;

  -- Recover expired slots OR cancelled slots whose upstream unwind grace period (6s) has elapsed.
  if cur.ticket is not null and (
    cur.expires_at <= clock_timestamp()
    or (cur.state = 'cancelling' and cur.cancel_requested_at is not null and cur.cancel_requested_at <= clock_timestamp() - interval '6 seconds')
  ) then
    update workspace_private.inference_slots
       set ticket = null,
           owner_id = null,
           job_id = null,
           kind = null,
           expires_at = null,
           cancel_requested_at = null,
           state = 'idle',
           last_released_at = clock_timestamp(),
           release_reason = case when cur.state = 'cancelling' then 'cancel_grace_elapsed' else 'lease_expired' end
     where id = 1;
  end if;

  select * into cur from workspace_private.inference_slots where id = 1;
  if cur.ticket is not null and cur.expires_at > clock_timestamp() then
    return null;
  end if;

  t := gen_random_uuid();
  update workspace_private.inference_slots
     set ticket = t,
         owner_id = u,
         job_id = slot_job,
         kind = slot_kind,
         state = 'active',
         acquired_at = clock_timestamp(),
         heartbeat_at = clock_timestamp(),
         cancel_requested_at = null,
         expires_at = clock_timestamp() + make_interval(secs => greatest(5, least(ttl_seconds, 400)))
   where id = 1;

  if slot_kind = 'embed' then
    insert into public.audit_logs(owner_id, action) values (u, 'direct.embed');
  elsif slot_kind = 'temp_chat' then
    insert into public.audit_logs(owner_id, action) values (u, 'direct.temp_chat');
  end if;
  return t;
end $$;

create or replace function public.direct_slot_status()
returns jsonb language plpgsql stable security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  cur workspace_private.inference_slots;
  is_busy boolean;
  retry_after integer := 0;
begin
  if u is null then raise exception 'Authentication required'; end if;
  select * into cur from workspace_private.inference_slots where id = 1;

  is_busy := cur.ticket is not null
    and cur.expires_at > clock_timestamp()
    and not (cur.state = 'cancelling' and cur.cancel_requested_at is not null and cur.cancel_requested_at <= clock_timestamp() - interval '6 seconds');

  if is_busy then
    retry_after := greatest(1, least(30, ceil(extract(epoch from (cur.expires_at - clock_timestamp())))::integer));
  end if;

  return jsonb_build_object(
    'busy', is_busy,
    'state', case when is_busy then cur.state else 'idle' end,
    'kind', case when is_busy then cur.kind else null end,
    'owned_by_caller', case when is_busy then cur.owner_id = u else false end,
    'acquired_at', case when is_busy then cur.acquired_at else null end,
    'heartbeat_at', case when is_busy then cur.heartbeat_at else null end,
    'expires_at', case when is_busy then cur.expires_at else null end,
    'last_released_at', cur.last_released_at,
    'release_reason', cur.release_reason,
    'retry_after_seconds', retry_after
  );
end $$;

-- Transition bound slot into 'cancelling' with a bounded 5s unwind TTL instead of releasing while upstream Ollama is still unwinding;
-- the stream's finally block immediately calls direct_release_slot once upstream socket terminates.
create or replace function public.workspace_cancel(job uuid)
returns void language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
begin
  if u is null then return; end if;
  update public.generation_jobs
     set status = 'cancelled',
         lease = null,
         error_code = 'cancelled',
         termination_reason = 'cancelled'
   where id = job
     and owner_id = u
     and status in ('queued', 'running');

  update workspace_private.inference_slots
     set state = 'cancelling',
         cancel_requested_at = clock_timestamp(),
         expires_at = least(coalesce(expires_at, clock_timestamp() + interval '5 seconds'), clock_timestamp() + interval '5 seconds')
   where id = 1
     and owner_id = u
     and ticket is not null
     and (job_id = job or job_id is null);
end $$;

create or replace function public.direct_cancel_conversation_jobs(p_conversation uuid)
returns jsonb language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  v_cancelled uuid[];
  v_still_unwinding boolean := false;
begin
  if u is null then raise exception 'Authentication required'; end if;

  with updated as (
    update public.generation_jobs
       set status = 'cancelled',
           lease = null,
           error_code = 'cancelled',
           termination_reason = 'cancelled'
     where owner_id = u
       and conversation_id = p_conversation
       and status in ('queued', 'running')
     returning id
  )
  select coalesce(array_agg(id), '{}') into v_cancelled from updated;

  update workspace_private.inference_slots s
     set state = 'cancelling',
         cancel_requested_at = clock_timestamp(),
         expires_at = least(coalesce(s.expires_at, clock_timestamp() + interval '5 seconds'), clock_timestamp() + interval '5 seconds')
   where s.id = 1
     and s.owner_id = u
     and s.ticket is not null
     and (
       s.job_id = any(v_cancelled)
       or s.job_id in (
         select id from public.generation_jobs g
          where g.owner_id = u and g.conversation_id = p_conversation
       )
     );

  select exists (
    select 1 from workspace_private.inference_slots s
     where s.id = 1 and s.owner_id = u and s.ticket is not null and s.expires_at > clock_timestamp()
  ) into v_still_unwinding;

  return jsonb_build_object(
    'cancelled_job_ids', to_jsonb(coalesce(v_cancelled, '{}')),
    'slot_clear', not v_still_unwinding
  );
end $$;

-- Update direct_route_context to accept 'continue' and surface existing partial/artifact metadata.
drop function if exists public.direct_route_context(uuid, text, boolean);

create or replace function public.direct_route_context(
  conversation uuid,
  kind text default 'chat',
  p_personalize boolean default true
) returns jsonb language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  ctx jsonb;
  prev_job jsonb;
  proj_name text;
  conv_summary text;
  has_knowledge boolean;
  prefs record;
  prior_artifacts integer := 0;
begin
  if u is null then raise exception 'Authentication required'; end if;

  select display_name into prefs from public.profiles where owner_id = u;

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
      'error_code', g.error_code,
      'done_reason', g.done_reason,
      'termination_reason', g.termination_reason
    ) into prev_job
      from public.generation_jobs g
     where g.conversation_id = conversation and g.owner_id = u
     order by g.created_at desc
     limit 1;

    select count(*)::integer into prior_artifacts
      from public.artifacts a
     where a.conversation_id = conversation and a.owner_id = u and a.status = 'ready';
  end if;

  has_knowledge := exists (select 1 from public.document_chunks c where c.owner_id = u)
    or (
      p_personalize and exists (
        select 1 from public.memories m
        join public.user_preferences p using (owner_id)
        where m.owner_id = u and p.memory_enabled and p.personalize_enabled
      )
    );

  return jsonb_build_object(
    'messages', coalesce(ctx, '[]'::jsonb),
    'project_name', proj_name,
    'summary', conv_summary,
    'has_knowledge', has_knowledge,
    'previous_job', prev_job,
    'prior_artifacts_count', prior_artifacts
  );
end $$;

-- Update direct_submit to support 'continue' cleanly (reusing assistant target_id without duplicating user prompt).
drop function if exists public.direct_submit(text, uuid, text, text, uuid, text, jsonb, uuid, boolean);

create or replace function public.direct_submit(
  kind text,
  conversation uuid,
  selected_model text,
  prompt text default null,
  attachment uuid default null,
  mode text default 'standard',
  routing_meta jsonb default '{}'::jsonb,
  p_idempotency_key uuid default null,
  p_personalize boolean default true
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
  use_memories boolean;
  pref_row public.user_preferences;
  partial_target text := null;
  has_turn_artifact boolean := false;
begin
  if u is null or kind not in ('chat', 'retry', 'continue', 'summary', 'document') then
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

  if p_idempotency_key is not null then
    select * into job_row
      from public.generation_jobs
     where owner_id = u and idempotency_key = p_idempotency_key
     limit 1;
    if found then
      raise exception 'Duplicate request';
    end if;
  end if;

  update public.generation_jobs g
     set status = 'failed', lease = null, error_code = coalesce(g.error_code, 'expired'), termination_reason = coalesce(g.termination_reason, 'lease_expired')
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
   where owner_id = u and action in ('submit.chat','submit.retry','submit.continue','submit.summary','submit.document','direct.embed','direct.temp_chat')
     and created_at > now() - interval '1 minute';
  if minute_count >= 12 then
    raise exception 'Rate limit exceeded';
  end if;

  if kind = 'document' then
    if not exists (select 1 from public.attachments where id = attachment and owner_id = u) then
      raise exception 'Attachment unavailable';
    end if;
    insert into public.documents(owner_id, attachment_id, status, error_message, updated_at)
    values (u, attachment, 'queued', null, now())
    on conflict (attachment_id) do update
      set status = 'queued',
          error_message = null,
          updated_at = now()
      where public.documents.owner_id = u
    returning id into doc;
    if doc is null then
      raise exception 'Attachment unavailable';
    end if;
    delete from public.document_chunks where document_id = doc and owner_id = u;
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
      if kind = 'continue' and last_turn.role = 'assistant' then
        partial_target := last_turn.content;
      end if;
      if last_turn.role = 'assistant' then
        has_turn_artifact := exists (
          select 1 from public.artifacts a
           where a.owner_id = u and a.message_id = last_turn.id and a.status = 'ready'
        );
      end if;
    end if;
  end if;

  insert into public.generation_jobs(
    owner_id, provider_id, conversation_id, document_id, target_id,
    model, mode, response_mode, routing_meta, idempotency_key,
    kind, status, attempt, lease, expires_at, execution_mode
  ) values (
    u, null, conversation, doc,
    case when kind in ('retry', 'continue') and last_turn.role = 'assistant' then last_turn.id end,
    selected_model, mode, mode, coalesce(routing_meta, '{}'::jsonb) || jsonb_build_object('personalize', p_personalize),
    p_idempotency_key,
    kind, 'running', 1, gen_random_uuid(),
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

  select * into pref_row from public.user_preferences where owner_id = u;
  use_memories := coalesce(p_personalize, true) and coalesce(pref_row.memory_enabled, false) and coalesce(pref_row.personalize_enabled, true);

  select (
    exists (select 1 from public.document_chunks c where c.owner_id = u)
    or (use_memories and exists (select 1 from public.memories m where m.owner_id = u))
  ) into has_vectors;

  return jsonb_build_object(
    'id', job_row.id,
    'lease', job_row.lease,
    'kind', job_row.kind,
    'model', job_row.model,
    'mode', job_row.response_mode,
    'messages', coalesce(ctx, '[]'::jsonb),
    'partial_target', partial_target,
    'has_turn_artifact', has_turn_artifact,
    'file', file,
    'summary', (select left(summary, 4000) from public.conversations where id = job_row.conversation_id),
    'has_context', has_vectors,
    'has_embeddings', (
      exists (select 1 from public.document_chunks c where c.owner_id = u and c.embedding is not null)
      or (use_memories and exists (select 1 from public.memories m where m.owner_id = u and m.embedding is not null))
    )
  );
end $$;

-- Update direct_complete to preserve both messages.metadata & documents.error_message, plus done_reason & termination_reason.
drop function if exists public.direct_complete(uuid, uuid, text, jsonb, boolean, jsonb, text, boolean, uuid[]);
drop function if exists public.direct_complete(uuid, uuid, text, jsonb, boolean, jsonb, text, boolean, uuid[], text, text);

create or replace function public.direct_complete(
  job uuid,
  ticket uuid,
  answer text,
  metrics jsonb,
  success boolean,
  chunks jsonb default '[]'::jsonb,
  err_code text default null::text,
  save_partial boolean default false,
  artifact_ids uuid[] default '{}',
  p_termination_reason text default null::text,
  p_done_reason text default null::text
) returns uuid language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  j public.generation_jobs;
  saved_message_id uuid;
  should_persist_answer boolean;
  safe_metrics jsonb;
begin
  if u is null then raise exception 'Authentication required'; end if;
  select * into j
    from public.generation_jobs
   where id = job and owner_id = u and execution_mode = 'direct' and lease = ticket and status = 'running'
   for update;
  if not found then
    return null;
  end if;

  if length(answer) > 131072 or pg_column_size(metrics) > 8192 then
    raise exception 'Result limit';
  end if;

  safe_metrics := coalesce(metrics, '{}'::jsonb);
  should_persist_answer := success or (save_partial and length(trim(answer)) > 0 and j.kind in ('chat', 'retry', 'continue'));

  if success and j.kind = 'document' then
    if jsonb_array_length(chunks) not between 1 and 256 then
      raise exception 'Chunk limit';
    end if;
    insert into public.document_chunks(owner_id, document_id, ordinal, content, embedding, embedding_model)
    select j.owner_id, j.document_id, ord, x->>'text', (x->>'vector')::extensions.vector, x->>'model'
      from jsonb_array_elements(chunks) with ordinality as a(x, ord);
  elsif success and j.kind = 'summary' then
    update public.conversations set summary = answer where id = j.conversation_id;
  elsif should_persist_answer and j.target_id is not null then
    insert into public.message_revisions(owner_id, message_id, content)
    select owner_id, id, content from public.messages where id = j.target_id;
    update public.messages
       set content = answer,
           metadata = safe_metrics
     where id = j.target_id
     returning id into saved_message_id;
  elsif should_persist_answer then
    insert into public.messages(owner_id, conversation_id, role, content, metadata)
    values (j.owner_id, j.conversation_id, 'assistant', answer, safe_metrics)
    returning id into saved_message_id;
  end if;

  if saved_message_id is not null and coalesce(array_length(artifact_ids, 1), 0) > 0 then
    update public.artifacts
       set message_id = saved_message_id
     where id = any(artifact_ids)
       and owner_id = u
       and conversation_id = j.conversation_id;
  end if;

  update public.documents
     set status = case when success then 'ready' else 'failed' end,
         error_message = case when success then null else left(coalesce(safe_metrics->>'error_message', err_code, 'Indexing failed'), 500) end,
         updated_at = now()
   where id = j.document_id;
  update public.conversations set updated_at = now() where id = j.conversation_id;
  update public.generation_jobs
     set status = case when success then 'done' else 'failed' end,
         lease = null,
         error_code = case when success then null else err_code end,
         done_reason = left(coalesce(p_done_reason, safe_metrics->>'done_reason'), 64),
         termination_reason = left(coalesce(p_termination_reason, safe_metrics->>'termination_reason', case when success then 'completed' else coalesce(err_code, 'failed') end), 64)
   where id = j.id;
  insert into public.usage_logs(job_id, owner_id, model, mode, metrics)
  values (j.id, j.owner_id, j.model, coalesce(j.response_mode, j.mode, 'standard'), safe_metrics);

  return saved_message_id;
end $$;

do $$ declare f regprocedure; begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and proname in (
         'direct_release_slot',
         'direct_renew_slot',
         'direct_acquire_slot',
         'direct_slot_status',
         'workspace_cancel',
         'direct_cancel_conversation_jobs',
         'direct_route_context',
         'direct_submit',
         'direct_complete'
       )
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to authenticated', f);
  end loop;
end $$;
