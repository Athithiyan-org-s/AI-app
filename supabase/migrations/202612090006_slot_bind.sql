-- Bind inference_slots.job_id after direct_submit and ensure workspace_cancel
-- releases the owner's slot immediately.

create or replace function public.direct_bind_slot(slot_ticket uuid, slot_job uuid)
returns void language plpgsql security definer set search_path='' as $$
declare u uuid = auth.uid();
begin
  if u is null or slot_ticket is null or slot_job is null then return; end if;
  update workspace_private.inference_slots
     set job_id = slot_job
   where id = 1 and ticket = slot_ticket and owner_id = u;
end $$;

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
   where id = 1 and owner_id = u and (job_id = job or job_id is null);
end $$;

revoke all on function public.direct_bind_slot(uuid, uuid) from public, anon, authenticated;
grant execute on function public.direct_bind_slot(uuid, uuid) to authenticated;
