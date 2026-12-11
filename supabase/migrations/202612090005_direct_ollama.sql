-- Direct Ollama backend integration: nullable worker provider, response modes,
-- global single-slot inference lock, per-minute rate limiting, and owner-scoped direct RPCs.
-- Idempotent across both fresh databases (0001..0003) and existing local dev stacks.

alter table public.generation_jobs alter column provider_id drop not null;

alter table public.generation_jobs
  add column if not exists execution_mode text not null default 'worker'
    check (execution_mode in ('direct', 'worker')),
  add column if not exists response_mode text not null default 'standard'
    check (response_mode in ('fast', 'standard', 'deep')),
  add column if not exists error_code text;

create index if not exists audit_owner_recent on public.audit_logs(owner_id, created_at desc);

create unique index if not exists one_active_direct_inference
  on public.generation_jobs((1))
  where provider_id is null and status = 'running';

create table if not exists workspace_private.inference_slots (
  id integer primary key check (id = 1),
  ticket uuid,
  owner_id uuid,
  job_id uuid,
  kind text,
  expires_at timestamptz
);

insert into workspace_private.inference_slots (id) values (1)
on conflict (id) do nothing;

create or replace function public.workspace_cancel(job uuid)
returns void language plpgsql security definer set search_path='' as $$
declare u uuid = auth.uid();
begin
  if u is null then return; end if;
  update public.generation_jobs
     set status = 'cancelled', lease = null, error_code = 'cancelled'
   where id = job and owner_id = u and status in ('queued', 'running');
  update workspace_private.inference_slots
     set ticket = null, owner_id = null, job_id = null, kind = null, expires_at = null
   where id = 1 and job_id = job and owner_id = u;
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
begin
  if u is null or slot_kind not in ('chat', 'retry', 'summary', 'document', 'embed') then
    raise exception 'Invalid slot request';
  end if;
  perform pg_advisory_xact_lock(hashtextextended(u::text || ':rate', 0));
  if slot_kind = 'embed' then
    select count(*) into recent_count
      from public.audit_logs
     where owner_id = u and action in ('submit.chat','submit.retry','submit.summary','submit.document','direct.embed')
       and created_at > now() - interval '1 minute';
    if recent_count >= max_per_minute then
      raise exception 'Rate limit exceeded';
    end if;
  end if;

  perform 1 from workspace_private.inference_slots where id = 1 for update;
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
  end if;
  return t;
end $$;

create or replace function public.direct_renew_slot(slot_ticket uuid, ttl_seconds integer default 60)
returns boolean language plpgsql security definer set search_path='' as $$
declare u uuid = auth.uid();
begin
  if u is null or slot_ticket is null then return false; end if;
  update workspace_private.inference_slots
     set expires_at = clock_timestamp() + make_interval(secs => greatest(5, least(ttl_seconds, 400)))
   where id = 1 and ticket = slot_ticket and owner_id = u;
  return found;
end $$;

create or replace function public.direct_release_slot(slot_ticket uuid)
returns void language plpgsql security definer set search_path='' as $$
declare u uuid = auth.uid();
begin
  if u is null or slot_ticket is null then return; end if;
  update workspace_private.inference_slots
     set ticket = null, owner_id = null, job_id = null, kind = null, expires_at = null
   where id = 1 and ticket = slot_ticket and owner_id = u;
end $$;

create or replace function public.direct_submit(
  kind text,
  conversation uuid,
  selected_model text,
  prompt text default null,
  attachment uuid default null,
  mode text default 'standard'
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

  perform pg_advisory_xact_lock(hashtextextended(u::text, 0));

  -- Expire abandoned direct jobs whose Edge Function lease elapsed.
  update public.generation_jobs
     set status = 'failed', lease = null, error_code = 'expired'
   where provider_id is null and status = 'running' and expires_at < clock_timestamp();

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
    model, kind, status, attempt, lease, expires_at, execution_mode, response_mode
  ) values (
    u, null, conversation, doc,
    case when kind = 'retry' and last_turn.role = 'assistant' then last_turn.id end,
    selected_model, kind, 'running', 1, gen_random_uuid(),
    clock_timestamp() + interval '180 seconds', 'direct', mode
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

create or replace function public.direct_progress(job uuid, ticket uuid, delta text default '')
returns boolean language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  j public.generation_jobs;
begin
  if u is null then return false; end if;
  select * into j from public.generation_jobs where id = job and owner_id = u for update;
  if not found or j.execution_mode <> 'direct' or j.lease is distinct from ticket or j.status <> 'running' then
    return false;
  end if;
  update public.generation_jobs set expires_at = clock_timestamp() + interval '180 seconds' where id = j.id;
  if delta <> '' then
    insert into public.generation_events(owner_id, job_id, attempt, delta)
    values (j.owner_id, j.id, j.attempt, delta);
  end if;
  return true;
end $$;

create or replace function public.direct_complete(
  job uuid,
  ticket uuid,
  answer text,
  metrics jsonb,
  success boolean,
  chunks jsonb default '[]',
  err_code text default null
) returns void language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  j public.generation_jobs;
begin
  if u is null then raise exception 'Authentication required'; end if;
  select * into j
    from public.generation_jobs
   where id = job and owner_id = u and execution_mode = 'direct' and lease = ticket and status = 'running'
   for update;
  if not found then
    return;
  end if;

  if length(answer) > 131072 or pg_column_size(metrics) > 4096 then
    raise exception 'Result limit';
  end if;

  if success and j.kind = 'document' then
    if jsonb_array_length(chunks) not between 1 and 256 then
      raise exception 'Chunk limit';
    end if;
    insert into public.document_chunks(owner_id, document_id, ordinal, content, embedding, embedding_model)
    select j.owner_id, j.document_id, ord, x->>'text', (x->>'vector')::extensions.vector, x->>'model'
      from jsonb_array_elements(chunks) with ordinality as a(x, ord);
  elsif success and j.kind = 'summary' then
    update public.conversations set summary = answer where id = j.conversation_id;
  elsif success and j.target_id is not null then
    insert into public.message_revisions(owner_id, message_id, content)
    select owner_id, id, content from public.messages where id = j.target_id;
    update public.messages set content = answer where id = j.target_id;
  elsif success then
    insert into public.messages(owner_id, conversation_id, role, content)
    values (j.owner_id, j.conversation_id, 'assistant', answer);
  end if;

  update public.documents
     set status = case when success then 'ready' else 'failed' end
   where id = j.document_id;
  update public.conversations set updated_at = now() where id = j.conversation_id;
  update public.generation_jobs
     set status = case when success then 'done' else 'failed' end,
         lease = null,
         error_code = case when success then null else err_code end
   where id = j.id;
  insert into public.usage_logs(job_id, owner_id, model, metrics)
  values (j.id, j.owner_id, j.model, metrics);
end $$;

create or replace function public.direct_context(
  job uuid,
  ticket uuid,
  query_text text,
  query_vector extensions.vector,
  version text
) returns table(content text) language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  j public.generation_jobs;
begin
  select * into strict j
    from public.generation_jobs
   where id = job and owner_id = u and execution_mode = 'direct' and lease = ticket and status = 'running'
   for update;
  return query
  select x.content from (
    select c.content, c.embedding, c.embedding_model from public.document_chunks c where c.owner_id = j.owner_id
    union all
    select m.content, m.embedding, m.embedding_model
      from public.memories m
      join public.user_preferences p using (owner_id)
     where m.owner_id = j.owner_id and p.memory_enabled
  ) x
  where (x.embedding is not null and x.embedding_model = version and query_vector is not null)
     or to_tsvector('simple', x.content) @@ plainto_tsquery('simple', query_text)
  order by (
    ts_rank(to_tsvector('simple', x.content), plainto_tsquery('simple', query_text)) +
    case when x.embedding_model = version then coalesce(1 - (x.embedding operator(extensions.<=>) query_vector), 0) else 0 end
  ) desc
  limit 4;
end $$;

create or replace function public.direct_memory_pending(version text)
returns table(id uuid, content text) language sql stable security definer set search_path='' as $$
  select m.id, m.content
    from public.memories m
    join public.user_preferences s using (owner_id)
   where m.owner_id = auth.uid()
     and s.memory_enabled
     and (m.embedding is null or m.embedding_model is distinct from version)
   order by m.updated_at
   limit 8;
$$;

create or replace function public.direct_memory_index(
  memory uuid,
  original text,
  version text,
  embedding extensions.vector
) returns void language sql security definer set search_path='' as $$
  update public.memories m
     set embedding = $4, embedding_model = version
   where m.id = memory and m.owner_id = auth.uid() and m.content = original;
$$;

do $$ declare f regprocedure; begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and (proname like 'direct_%' or proname = 'workspace_cancel')
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to authenticated', f);
  end loop;
end $$;
