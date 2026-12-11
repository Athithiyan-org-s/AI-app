-- Master UI/UX Redesign backend support:
--   * user_preferences extensions (custom_instructions, default_effort, enter_to_send, personalize_enabled, voice_dictation_enabled)
--   * documents failure diagnostics & retry-safe upsert + attachment deletion
--   * user-controlled Work mode tasks (workspace_tasks)
--   * direct_usage_summary RPC (exact real counts, zero fabricated limits)
--   * personalize flag & temporary-chat rate/slot support

alter table public.user_preferences
  add column if not exists custom_instructions text not null default '' check (length(custom_instructions) <= 2000),
  add column if not exists default_effort text not null default 'auto' check (default_effort in ('auto', 'fast', 'standard', 'deep')),
  add column if not exists enter_to_send boolean not null default true,
  add column if not exists personalize_enabled boolean not null default true,
  add column if not exists voice_dictation_enabled boolean not null default false;

grant insert(owner_id, appearance, memory_enabled, custom_instructions, default_effort, enter_to_send, personalize_enabled, voice_dictation_enabled),
      update(appearance, memory_enabled, custom_instructions, default_effort, enter_to_send, personalize_enabled, voice_dictation_enabled)
  on public.user_preferences to authenticated;

grant delete on public.attachments to authenticated;

drop policy if exists workspace_delete on storage.objects;
create policy workspace_delete on storage.objects
  for delete to authenticated
  using (
    bucket_id = 'workspace-files'
    and (storage.foldername(name))[1] = (select auth.uid())::text
  );

alter table public.documents
  add column if not exists error_message text check (error_message is null or length(error_message) <= 500),
  add column if not exists updated_at timestamptz not null default now();

create table if not exists public.workspace_tasks (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users on delete cascade,
  project_id uuid,
  conversation_id uuid,
  title text not null check (length(trim(title)) between 1 and 140),
  goal text not null default '' check (length(goal) <= 4000),
  status text not null default 'idle' check (status in ('idle', 'running', 'paused', 'completed', 'cancelled', 'failed')),
  steps jsonb not null default '[]'::jsonb check (pg_column_size(steps) <= 32768),
  created_at timestamptz not null default clock_timestamp(),
  updated_at timestamptz not null default clock_timestamp(),
  foreign key (owner_id, project_id) references public.projects(owner_id, id) on delete set null (project_id),
  foreign key (owner_id, conversation_id) references public.conversations(owner_id, id) on delete set null (conversation_id)
);

create index if not exists workspace_tasks_owner_recent on public.workspace_tasks(owner_id, updated_at desc);

alter table public.workspace_tasks enable row level security;
revoke all on public.workspace_tasks from public, anon, authenticated;
grant select, insert(owner_id, project_id, conversation_id, title, goal, status, steps),
      update(project_id, conversation_id, title, goal, status, steps, updated_at),
      delete
  on public.workspace_tasks to authenticated;

drop policy if exists owner_read on public.workspace_tasks;
create policy owner_read on public.workspace_tasks for select to authenticated using (owner_id = (select auth.uid()));
drop policy if exists owner_insert on public.workspace_tasks;
create policy owner_insert on public.workspace_tasks for insert to authenticated with check (owner_id = (select auth.uid()));
drop policy if exists owner_update on public.workspace_tasks;
create policy owner_update on public.workspace_tasks for update to authenticated
  using (owner_id = (select auth.uid())) with check (owner_id = (select auth.uid()));
drop policy if exists owner_delete on public.workspace_tasks;
create policy owner_delete on public.workspace_tasks for delete to authenticated using (owner_id = (select auth.uid()));

drop trigger if exists workspace_tasks_quota on public.workspace_tasks;
create trigger workspace_tasks_quota before insert on public.workspace_tasks
  for each row execute function workspace_private.limit_inserts('200');

-- Allow temporary-chat & document-retry slot kinds cleanly while preserving 12/min rate limit & max 1 concurrent slot.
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
begin
  if u is null or slot_kind not in ('chat', 'retry', 'summary', 'document', 'embed', 'temp_chat') then
    raise exception 'Invalid slot request';
  end if;
  perform pg_advisory_xact_lock(hashtextextended(u::text || ':rate', 0));
  if slot_kind in ('embed', 'temp_chat') then
    select count(*) into recent_count
      from public.audit_logs
     where owner_id = u and action in ('submit.chat','submit.retry','submit.summary','submit.document','direct.embed','direct.temp_chat')
       and created_at > now() - interval '1 minute';
    if recent_count >= max_per_minute then
      raise exception 'Rate limit exceeded';
    end if;
  end if;

  perform 1 from workspace_private.inference_slots where id = 1 for update;

  update workspace_private.inference_slots
     set ticket = null, owner_id = null, job_id = null, kind = null, expires_at = null
   where id = 1 and ticket is not null and expires_at <= clock_timestamp();

  if exists (
    select 1 from workspace_private.inference_slots
     where id = 1 and ticket is not null and expires_at > clock_timestamp()
  ) then
    return null;
  end if;

  t := gen_random_uuid();
  update workspace_private.inference_slots
     set ticket = t,
         owner_id = u,
         job_id = slot_job,
         kind = slot_kind,
         expires_at = clock_timestamp() + make_interval(secs => greatest(5, least(ttl_seconds, 400)))
   where id = 1;

  if slot_kind = 'embed' then
    insert into public.audit_logs(owner_id, action) values (u, 'direct.embed');
  elsif slot_kind = 'temp_chat' then
    insert into public.audit_logs(owner_id, action) values (u, 'direct.temp_chat');
  end if;
  return t;
end $$;

-- Update direct_route_context to respect p_personalize flag when checking memories.
drop function if exists public.direct_route_context(uuid, text);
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
      'error_code', g.error_code
    ) into prev_job
      from public.generation_jobs g
     where g.conversation_id = conversation and g.owner_id = u
     order by g.created_at desc
     limit 1;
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
    'previous_job', prev_job
  );
end $$;

-- Update direct_submit to make failed document indexing cleanly retryable and accept p_personalize.
drop function if exists public.direct_submit(text, uuid, text, text, uuid, text, jsonb, uuid);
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
   where owner_id = u and action in ('submit.chat','submit.retry','submit.summary','submit.document','direct.embed','direct.temp_chat')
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
    end if;
  end if;

  insert into public.generation_jobs(
    owner_id, provider_id, conversation_id, document_id, target_id,
    model, mode, response_mode, routing_meta, idempotency_key,
    kind, status, attempt, lease, expires_at, execution_mode
  ) values (
    u, null, conversation, doc,
    case when kind = 'retry' and last_turn.role = 'assistant' then last_turn.id end,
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
    'file', file,
    'summary', (select left(summary, 4000) from public.conversations where id = job_row.conversation_id),
    'has_context', has_vectors,
    'has_embeddings', (
      exists (select 1 from public.document_chunks c where c.owner_id = u and c.embedding is not null)
      or (use_memories and exists (select 1 from public.memories m where m.owner_id = u and m.embedding is not null))
    )
  );
end $$;

-- Update direct_context to gate memories strictly on p_personalize.
drop function if exists public.direct_context(uuid, uuid, text, text, text);
drop function if exists public.direct_context(uuid, uuid, text, text, text, boolean);

create or replace function public.direct_context(
  job uuid,
  ticket uuid,
  query_text text,
  query_vector text default null,
  version text default null,
  p_personalize boolean default true
) returns table(source text, content text, rank double precision)
language plpgsql stable security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  use_memories boolean;
  vec extensions.vector(768);
begin
  if u is null or not exists (
    select 1 from public.generation_jobs g
     where g.id = job and g.owner_id = u and g.execution_mode = 'direct' and g.lease = ticket and g.status = 'running'
  ) then
    raise exception 'Context denied';
  end if;

  if query_vector is not null and length(trim(query_vector)) > 0 then
    vec := query_vector::extensions.vector(768);
  end if;

  select coalesce(p_personalize, true) and memory_enabled and personalize_enabled
    into use_memories
    from public.user_preferences
   where owner_id = u;

  return query (
    select 'document'::text as source, c.content,
           case when vec is not null and c.embedding is not null and c.embedding_model = version
                then 1.0 - (c.embedding <=> vec)
                else ts_rank(to_tsvector('english', c.content), websearch_to_tsquery('english', query_text))::double precision + 0.05 end as rank
      from public.document_chunks c
     where c.owner_id = u
       and (
         (vec is not null and c.embedding is not null and c.embedding_model = version)
         or to_tsvector('english', c.content) @@ websearch_to_tsquery('english', query_text)
         or c.content ilike '%' || left(query_text, 40) || '%'
       )
     order by rank desc
     limit 6
  ) union all (
    select 'memory'::text as source, m.content,
           case when vec is not null and m.embedding is not null and m.embedding_model = version
                then 1.0 - (m.embedding <=> vec)
                else ts_rank(to_tsvector('english', m.content), websearch_to_tsquery('english', query_text))::double precision + 0.05 end as rank
      from public.memories m
     where coalesce(use_memories, false)
       and m.owner_id = u
     order by rank desc
     limit 4
  )
  order by rank desc
  limit 8;
end $$;

-- Update direct_complete to persist document error_message on failed indexing.
drop function if exists public.direct_complete(uuid, uuid, text, jsonb, boolean, jsonb, text, boolean, uuid[]);

create or replace function public.direct_complete(
  job uuid,
  ticket uuid,
  answer text,
  metrics jsonb,
  success boolean,
  chunks jsonb default '[]'::jsonb,
  err_code text default null::text,
  save_partial boolean default false,
  artifact_ids uuid[] default '{}'
) returns uuid language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  j public.generation_jobs;
  saved_message_id uuid;
  should_persist_answer boolean;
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

  should_persist_answer := success or (save_partial and length(trim(answer)) > 0 and j.kind in ('chat', 'retry'));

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
    update public.messages set content = answer where id = j.target_id returning id into saved_message_id;
  elsif should_persist_answer then
    insert into public.messages(owner_id, conversation_id, role, content)
    values (j.owner_id, j.conversation_id, 'assistant', answer)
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
         error_message = case when success then null else left(coalesce(metrics->>'error_message', err_code, 'Indexing failed'), 500) end,
         updated_at = now()
   where id = j.document_id;
  update public.conversations set updated_at = now() where id = j.conversation_id;
  update public.generation_jobs
     set status = case when success then 'done' else 'failed' end,
         lease = null,
         error_code = case when success then null else err_code end
   where id = j.id;
  insert into public.usage_logs(job_id, owner_id, model, mode, metrics)
  values (j.id, j.owner_id, j.model, coalesce(j.response_mode, j.mode, 'standard'), metrics);

  return saved_message_id;
end $$;

-- Authoritative owner-scoped usage summary (exact recorded counts & real configured limits only).
create or replace function public.direct_usage_summary()
returns jsonb language plpgsql stable security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  req_min bigint;
  req_hr bigint;
  total_j bigint;
  done_j bigint;
  fail_j bigint;
  cancel_j bigint;
  gen_tok bigint;
  prompt_tok bigint;
  att_cnt bigint;
  att_bytes bigint;
  art_cnt bigint;
  art_bytes bigint;
  mem_cnt bigint;
  proj_cnt bigint;
  conv_cnt bigint;
  recent jsonb;
begin
  if u is null then raise exception 'Authentication required'; end if;

  select count(*) into req_min
    from public.audit_logs
   where owner_id = u
     and action in ('submit.chat','submit.retry','submit.summary','submit.document','direct.embed','direct.temp_chat')
     and created_at > now() - interval '1 minute';

  select count(*) into req_hr
    from public.generation_jobs
   where owner_id = u
     and created_at > now() - interval '1 hour';

  select count(*),
         count(*) filter (where status = 'done'),
         count(*) filter (where status = 'failed'),
         count(*) filter (where status = 'cancelled')
    into total_j, done_j, fail_j, cancel_j
    from public.generation_jobs
   where owner_id = u;

  select coalesce(sum((metrics->>'eval_count')::bigint), 0),
         coalesce(sum((metrics->>'prompt_eval_count')::bigint), 0)
    into gen_tok, prompt_tok
    from public.usage_logs
   where owner_id = u;

  select count(*), coalesce(sum(bytes), 0) into att_cnt, att_bytes
    from public.attachments where owner_id = u;

  select count(*), coalesce(sum(size_bytes), 0) into art_cnt, art_bytes
    from public.artifacts where owner_id = u;

  select count(*) into mem_cnt from public.memories where owner_id = u;
  select count(*) into proj_cnt from public.projects where owner_id = u;
  select count(*) into conv_cnt from public.conversations where owner_id = u;

  select coalesce(jsonb_agg(jsonb_build_object('model', model, 'mode', mode, 'metrics', metrics, 'created_at', created_at) order by created_at desc), '[]'::jsonb)
    into recent
    from (
      select model, mode, metrics, created_at
        from public.usage_logs
       where owner_id = u
       order by created_at desc
       limit 20
    ) l;

  return jsonb_build_object(
    'requests_last_minute', req_min,
    'minute_limit', 12,
    'requests_last_hour', req_hr,
    'hourly_limit', 60,
    'total_jobs', total_j,
    'completed_jobs', done_j,
    'failed_jobs', fail_j,
    'cancelled_jobs', cancel_j,
    'generated_tokens', gen_tok,
    'prompt_tokens', prompt_tok,
    'attachment_count', att_cnt,
    'attachment_limit', 40,
    'attachment_bytes', att_bytes,
    'artifact_count', art_cnt,
    'artifact_limit', 100,
    'artifact_bytes', art_bytes,
    'artifact_bytes_limit', 52428800,
    'memory_count', mem_cnt,
    'memory_limit', 500,
    'project_count', proj_cnt,
    'project_limit', 100,
    'conversation_count', conv_cnt,
    'recent', recent
  );
end $$;

do $$ declare f regprocedure; begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and proname in ('direct_acquire_slot', 'direct_route_context', 'direct_submit', 'direct_context', 'direct_complete', 'direct_usage_summary')
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to authenticated', f);
  end loop;
end $$;
