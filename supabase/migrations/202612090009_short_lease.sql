-- Shorten direct job & slot lease to 20s (renewed every 3s) and auto-reclaim
-- inference_slots if the bound generation_jobs row is already terminal.

create or replace function public.direct_acquire_slot(
  slot_kind text,
  slot_job uuid default null,
  ttl_seconds integer default 20,
  max_per_minute integer default 12
) returns uuid language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  t uuid;
  recent_count bigint;
  cur workspace_private.inference_slots;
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

  select * into cur from workspace_private.inference_slots where id = 1 for update;
  if cur.ticket is not null and cur.expires_at > clock_timestamp() then
    if cur.job_id is not null and not exists (
      select 1 from public.generation_jobs g where g.id = cur.job_id and g.status = 'running'
    ) then
      -- Bound job already finished or was cancelled; reclaim the stale slot.
      null;
    else
      return null;
    end if;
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
  update public.generation_jobs set expires_at = clock_timestamp() + interval '20 seconds' where id = j.id;
  if delta <> '' then
    insert into public.generation_events(owner_id, job_id, attempt, delta)
    values (j.owner_id, j.id, j.attempt, delta);
  end if;
  return true;
end $$;
