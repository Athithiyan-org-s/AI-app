-- Idempotent retry keys, atomic slot-expiry cleanup, and portable partial-preservation support across fresh & local DBs.

alter table public.generation_jobs
  add column if not exists idempotency_key uuid;

create unique index if not exists job_owner_idempotency
  on public.generation_jobs(owner_id, idempotency_key)
  where idempotency_key is not null;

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

  -- Clear expired slot leases before checking active occupancy.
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
  end if;
  return t;
end $$;

drop function if exists public.direct_submit(text, uuid, text, text, uuid, text, jsonb);
drop function if exists public.direct_submit(text, uuid, text, text, uuid, text, jsonb, uuid);

create or replace function public.direct_submit(
  kind text,
  conversation uuid,
  selected_model text,
  prompt text default null,
  attachment uuid default null,
  mode text default 'standard',
  routing_meta jsonb default '{}'::jsonb,
  p_idempotency_key uuid default null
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
    model, mode, response_mode, routing_meta, idempotency_key,
    kind, status, attempt, lease, expires_at, execution_mode
  ) values (
    u, null, conversation, doc,
    case when kind = 'retry' and last_turn.role = 'assistant' then last_turn.id end,
    selected_model, mode, mode, coalesce(routing_meta, '{}'::jsonb), p_idempotency_key,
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

do $$ declare f regprocedure; begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and proname in ('direct_acquire_slot', 'direct_submit')
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to authenticated', f);
  end loop;
end $$;
