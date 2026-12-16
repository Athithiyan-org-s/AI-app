-- Count reserved slots as full-sized objects; caller-declared bytes are informational.
create function workspace_private.limit_inserts() returns trigger language plpgsql security definer set search_path='' as $$
declare n bigint;
begin
 perform pg_advisory_xact_lock(hashtextextended(new.owner_id::text||tg_table_name,0));
 execute format('select count(*) from public.%I where owner_id=$1',tg_table_name) into n using new.owner_id;
 if n>=tg_argv[0]::integer then raise exception 'Workspace quota reached'; end if;
 return new;
end $$;
create trigger attachment_quota before insert on public.attachments for each row execute function workspace_private.limit_inserts('40');
create trigger memory_quota before insert on public.memories for each row execute function workspace_private.limit_inserts('500');
create trigger project_quota before insert on public.projects for each row execute function workspace_private.limit_inserts('100');
create trigger conversation_quota before insert on public.conversations for each row execute function workspace_private.limit_inserts('10000');
grant update(owner_id) on public.profiles,public.user_preferences to authenticated;
create function public.worker_memory_batch(version text) returns table(id uuid,content text) language sql stable security definer set search_path='' as $$
 select m.id,m.content from public.memories m join public.model_providers p using(owner_id) join public.user_preferences s using(owner_id)
 where p.worker_uid=auth.uid() and s.memory_enabled and (m.embedding is null or m.embedding_model is distinct from version) order by m.updated_at limit 4
$$;
create function public.worker_memory_index(memory uuid,original text,version text,embedding extensions.vector) returns void
language sql security definer set search_path='' as $$
 update public.memories m set embedding=$4,embedding_model=version from public.model_providers p,public.user_preferences s
 where m.id=memory and m.content=original and p.owner_id=m.owner_id and p.worker_uid=auth.uid() and s.owner_id=m.owner_id and s.memory_enabled
$$;
revoke all on function public.worker_memory_batch(text),public.worker_memory_index(uuid,text,text,extensions.vector) from public,anon;
grant execute on function public.worker_memory_batch(text),public.worker_memory_index(uuid,text,text,extensions.vector) to authenticated;
grant insert,select on public.model_providers to service_role;
create function workspace_private.document_job_status() returns trigger language plpgsql security definer set search_path='' as $$
begin
 if new.document_id is not null and new.status in ('cancelled','failed') then
  update public.documents set status='failed' where id=new.document_id;
 end if;
 return new;
end $$;
create trigger document_terminal after update of status on public.generation_jobs for each row execute function workspace_private.document_job_status();
