-- Phase 01 & 02 support: persist non-sensitive thinking/timing metadata on messages,
-- allow artifacts/attachments to survive conversation deletion when preserved,
-- track conversation-attachment links (supporting shared files & forks),
-- add storage delete policy for workspace-files, and provide server-side
-- conversation deletion preview/execution RPCs with active-job cancellation.

alter table public.messages
  add column if not exists metadata jsonb not null default '{}'::jsonb;

alter table public.attachments
  add column if not exists conversation_id uuid references public.conversations(id) on delete set null,
  add column if not exists project_id uuid references public.projects(id) on delete set null,
  add column if not exists created_at timestamptz not null default now();

grant insert(conversation_id, project_id) on public.attachments to authenticated;

create table if not exists public.conversation_attachments (
  owner_id uuid not null default auth.uid() references auth.users on delete cascade,
  conversation_id uuid not null,
  attachment_id uuid not null,
  created_at timestamptz not null default now(),
  primary key (conversation_id, attachment_id),
  foreign key (owner_id, conversation_id) references public.conversations(owner_id, id) on delete cascade,
  foreign key (owner_id, attachment_id) references public.attachments(owner_id, id) on delete cascade
);

alter table public.conversation_attachments enable row level security;
revoke all on public.conversation_attachments from public, anon, authenticated;
grant select, insert, delete on public.conversation_attachments to authenticated;

drop policy if exists owner_read on public.conversation_attachments;
create policy owner_read on public.conversation_attachments
  for select to authenticated
  using (owner_id = (select auth.uid()));

drop policy if exists owner_insert on public.conversation_attachments;
create policy owner_insert on public.conversation_attachments
  for insert to authenticated
  with check (
    owner_id = (select auth.uid())
    and exists (select 1 from public.conversations c where c.id = conversation_id and c.owner_id = (select auth.uid()))
    and exists (select 1 from public.attachments a where a.id = attachment_id and a.owner_id = (select auth.uid()))
  );

drop policy if exists owner_delete on public.conversation_attachments;
create policy owner_delete on public.conversation_attachments
  for delete to authenticated
  using (owner_id = (select auth.uid()));

drop policy if exists workspace_files_delete on storage.objects;
create policy workspace_files_delete on storage.objects
  for delete to authenticated
  using (
    bucket_id = 'workspace-files'
    and (storage.foldername(name))[1] = (select auth.uid())::text
  );

do $$
declare c record;
begin
  for c in
    select conname
      from pg_constraint
     where conrelid = 'public.artifacts'::regclass
       and contype = 'f'
       and confrelid in ('public.conversations'::regclass, 'public.messages'::regclass)
  loop
    execute format('alter table public.artifacts drop constraint %I', c.conname);
  end loop;
end $$;

alter table public.artifacts
  alter column conversation_id drop not null,
  add column if not exists project_id uuid references public.projects(id) on delete set null;

do $$ begin
  if not exists (
    select 1 from pg_constraint
     where conrelid = 'public.artifacts'::regclass and conname = 'artifacts_conversation_fkey'
  ) then
    alter table public.artifacts
      add constraint artifacts_conversation_fkey
      foreign key (conversation_id) references public.conversations(id) on delete set null;
  end if;
  if not exists (
    select 1 from pg_constraint
     where conrelid = 'public.artifacts'::regclass and conname = 'artifacts_message_fkey'
  ) then
    alter table public.artifacts
      add constraint artifacts_message_fkey
      foreign key (message_id) references public.messages(id) on delete set null;
  end if;
end $$;

create or replace function public.workspace_fork(conversation uuid, before_id uuid)
returns uuid language plpgsql security definer set search_path='' as $$
declare
  u uuid = auth.uid();
  turn public.messages;
  fork_id uuid;
begin
  select * into strict turn
    from public.messages
   where id = before_id and conversation_id = conversation and owner_id = u and role = 'user';

  insert into public.conversations(owner_id, title, project_id)
  select owner_id, left(title, 88) || ' (revision)', project_id
    from public.conversations
   where id = conversation
  returning id into fork_id;

  insert into public.messages(owner_id, conversation_id, role, content, created_at)
  select owner_id, fork_id, role, content, created_at
    from public.messages
   where conversation_id = conversation and (created_at, id) < (turn.created_at, turn.id)
   order by created_at, id;

  -- Preserve shared attachment associations across forked conversations.
  insert into public.conversation_attachments(owner_id, conversation_id, attachment_id)
  select u, fork_id, a.id
    from public.attachments a
   where a.owner_id = u
     and (
       a.conversation_id = conversation
       or exists (
         select 1 from public.conversation_attachments ca
          where ca.owner_id = u and ca.conversation_id = conversation and ca.attachment_id = a.id
       )
     )
  on conflict do nothing;

  return fork_id;
end $$;

-- Persist sanitized metrics/thinking metadata on saved assistant messages cleanly.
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
     set status = case when success then 'ready' else 'failed' end
   where id = j.document_id;
  update public.conversations set updated_at = now() where id = j.conversation_id;
  update public.generation_jobs
     set status = case when success then 'done' else 'failed' end,
         lease = null,
         error_code = case when success then null else err_code end
   where id = j.id;
  insert into public.usage_logs(job_id, owner_id, model, mode, metrics)
  values (j.id, j.owner_id, j.model, coalesce(j.response_mode, j.mode, 'standard'), safe_metrics);

  return saved_message_id;
end $$;

create or replace function public.direct_cancel_conversation_jobs(p_conversation uuid)
returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
  v_cancelled uuid[];
begin
  if u is null then raise exception 'Authentication required'; end if;

  with updated as (
    update public.generation_jobs
       set status = 'cancelled',
           lease = null,
           error_code = 'cancelled'
     where owner_id = u
       and conversation_id = p_conversation
       and status in ('queued', 'running')
     returning id
  )
  select coalesce(array_agg(id), '{}') into v_cancelled from updated;

  update workspace_private.inference_slots s
     set ticket = null, owner_id = null, job_id = null, kind = null, expires_at = null
   where s.id = 1
     and s.owner_id = u
     and (
       s.job_id = any(v_cancelled)
       or s.job_id in (
         select id from public.generation_jobs g
          where g.owner_id = u and g.conversation_id = p_conversation
       )
     );

  return jsonb_build_object(
    'cancelled_job_ids', to_jsonb(coalesce(v_cancelled, '{}')),
    'slot_clear', not exists (
      select 1 from workspace_private.inference_slots s
       where s.id = 1 and s.owner_id = u and s.ticket is not null and s.expires_at > clock_timestamp()
    )
  );
end $$;

create or replace function public.direct_conversation_delete_preview(p_conversation uuid)
returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
  v_conv public.conversations;
  v_active_job uuid;
  v_exclusive_artifacts jsonb := '[]'::jsonb;
  v_shared_artifacts jsonb := '[]'::jsonb;
  v_exclusive_attachments jsonb := '[]'::jsonb;
  v_shared_attachments jsonb := '[]'::jsonb;
  v_unshared_count integer := 0;
  v_shared_count integer := 0;
begin
  if u is null then raise exception 'Authentication required'; end if;

  select * into v_conv
    from public.conversations
   where id = p_conversation and owner_id = u;

  if not found then
    return jsonb_build_object(
      'exists', false,
      'conversation_id', p_conversation,
      'active_job_id', null,
      'exclusive_artifacts', '[]'::jsonb,
      'shared_artifacts', '[]'::jsonb,
      'exclusive_attachments', '[]'::jsonb,
      'shared_attachments', '[]'::jsonb,
      'unshared_count', 0,
      'shared_count', 0
    );
  end if;

  select id into v_active_job
    from public.generation_jobs
   where owner_id = u and conversation_id = p_conversation and status in ('queued', 'running')
   limit 1;

  with art_candidates as (
    select a.id, a.filename, a.size_bytes, a.storage_bucket, a.storage_path, a.format,
           (
             (a.project_id is not null and exists (
               select 1 from public.conversations c2
                where c2.owner_id = u and c2.project_id = a.project_id and c2.id <> p_conversation
             ))
             or exists (
               select 1 from public.artifacts a2
                where a2.owner_id = u and a2.id <> a.id and a2.storage_path = a.storage_path
                  and a2.conversation_id is distinct from p_conversation
             )
           ) as is_shared
      from public.artifacts a
     where a.owner_id = u and a.conversation_id = p_conversation
  )
  select
    coalesce(jsonb_agg(jsonb_build_object(
      'id', id, 'filename', filename, 'size_bytes', size_bytes,
      'storage_bucket', storage_bucket, 'storage_path', storage_path, 'format', format
    )) filter (where not is_shared), '[]'::jsonb),
    coalesce(jsonb_agg(jsonb_build_object(
      'id', id, 'filename', filename, 'size_bytes', size_bytes, 'reason', 'shared_scope'
    )) filter (where is_shared), '[]'::jsonb)
  into v_exclusive_artifacts, v_shared_artifacts
  from art_candidates;

  with att_candidates as (
    select distinct a.id, a.name, a.bytes, (u::text || '/' || a.id::text) as storage_path,
           (
             exists (
               select 1 from public.conversation_attachments ca2
                where ca2.owner_id = u and ca2.attachment_id = a.id and ca2.conversation_id <> p_conversation
             )
             or (a.project_id is not null and exists (
               select 1 from public.conversations c2
                where c2.owner_id = u and c2.project_id = a.project_id and c2.id <> p_conversation
             ))
             or (a.project_id is not null and a.conversation_id is distinct from p_conversation)
           ) as is_shared
      from public.attachments a
     where a.owner_id = u
       and (
         a.conversation_id = p_conversation
         or exists (
           select 1 from public.conversation_attachments ca
            where ca.owner_id = u and ca.conversation_id = p_conversation and ca.attachment_id = a.id
         )
       )
  )
  select
    coalesce(jsonb_agg(jsonb_build_object(
      'id', id, 'filename', name, 'size_bytes', bytes,
      'storage_bucket', 'workspace-files', 'storage_path', storage_path
    )) filter (where not is_shared), '[]'::jsonb),
    coalesce(jsonb_agg(jsonb_build_object(
      'id', id, 'filename', name, 'size_bytes', bytes, 'reason', 'shared_scope'
    )) filter (where is_shared), '[]'::jsonb)
  into v_exclusive_attachments, v_shared_attachments
  from att_candidates;

  v_unshared_count := jsonb_array_length(v_exclusive_artifacts) + jsonb_array_length(v_exclusive_attachments);
  v_shared_count := jsonb_array_length(v_shared_artifacts) + jsonb_array_length(v_shared_attachments);

  return jsonb_build_object(
    'exists', true,
    'conversation_id', v_conv.id,
    'title', v_conv.title,
    'project_id', v_conv.project_id,
    'active_job_id', v_active_job,
    'exclusive_artifacts', v_exclusive_artifacts,
    'shared_artifacts', v_shared_artifacts,
    'exclusive_attachments', v_exclusive_attachments,
    'shared_attachments', v_shared_attachments,
    'unshared_count', v_unshared_count,
    'shared_count', v_shared_count,
    'linked_tasks_count', 0
  );
end $$;

create or replace function public.direct_delete_confirmed_files(
  p_conversation uuid,
  p_artifact_ids uuid[] default '{}',
  p_attachment_ids uuid[] default '{}'
)
returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
  v_deleted_artifacts uuid[];
  v_deleted_attachments uuid[];
begin
  if u is null then raise exception 'Authentication required'; end if;

  with del_art as (
    delete from public.artifacts a
     where a.owner_id = u
       and a.conversation_id = p_conversation
       and a.id = any(coalesce(p_artifact_ids, '{}'))
       and not (a.project_id is not null and exists (
         select 1 from public.conversations c2
          where c2.owner_id = u and c2.project_id = a.project_id and c2.id <> p_conversation
       ))
       and not exists (
         select 1 from public.artifacts a2
          where a2.owner_id = u and a2.id <> a.id and a2.storage_path = a.storage_path
            and a2.conversation_id is distinct from p_conversation
       )
     returning a.id
  )
  select coalesce(array_agg(id), '{}') into v_deleted_artifacts from del_art;

  with del_att as (
    delete from public.attachments a
     where a.owner_id = u
       and a.id = any(coalesce(p_attachment_ids, '{}'))
       and (
         a.conversation_id = p_conversation
         or exists (
           select 1 from public.conversation_attachments ca
            where ca.owner_id = u and ca.conversation_id = p_conversation and ca.attachment_id = a.id
         )
       )
       and not exists (
         select 1 from public.conversation_attachments ca2
          where ca2.owner_id = u and ca2.attachment_id = a.id and ca2.conversation_id <> p_conversation
       )
       and not (a.project_id is not null and exists (
         select 1 from public.conversations c2
          where c2.owner_id = u and c2.project_id = a.project_id and c2.id <> p_conversation
       ))
       and not (a.project_id is not null and a.conversation_id is distinct from p_conversation)
     returning a.id
  )
  select coalesce(array_agg(id), '{}') into v_deleted_attachments from del_att;

  return jsonb_build_object(
    'deleted_artifact_ids', to_jsonb(coalesce(v_deleted_artifacts, '{}')),
    'deleted_attachment_ids', to_jsonb(coalesce(v_deleted_attachments, '{}'))
  );
end $$;

create or replace function public.direct_delete_conversation(
  p_conversation uuid,
  p_delete_files boolean default false
)
returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
  v_conv public.conversations;
  v_preserved_artifacts integer := 0;
  v_preserved_attachments integer := 0;
begin
  if u is null then raise exception 'Authentication required'; end if;

  select * into v_conv
    from public.conversations
   where id = p_conversation and owner_id = u
   for update;

  if not found then
    return jsonb_build_object(
      'ok', true,
      'already_deleted', true,
      'deleted_chat', false,
      'preserved_artifacts_count', 0,
      'preserved_attachments_count', 0
    );
  end if;

  perform public.direct_cancel_conversation_jobs(p_conversation);

  with upd_art as (
    update public.artifacts
       set conversation_id = null,
           message_id = null
     where owner_id = u and conversation_id = p_conversation
     returning id
  )
  select count(*) into v_preserved_artifacts from upd_art;

  with upd_att as (
    update public.attachments a
       set conversation_id = null
     where a.owner_id = u
       and (
         a.conversation_id = p_conversation
         or exists (
           select 1 from public.conversation_attachments ca
            where ca.owner_id = u and ca.conversation_id = p_conversation and ca.attachment_id = a.id
         )
       )
     returning a.id
  )
  select count(*) into v_preserved_attachments from upd_att;

  delete from public.conversation_attachments
   where owner_id = u and conversation_id = p_conversation;

  delete from public.conversations
   where id = p_conversation and owner_id = u;

  insert into public.audit_logs(owner_id, action)
  values (u, case when p_delete_files then 'delete.conversation_with_files' else 'delete.conversation' end);

  return jsonb_build_object(
    'ok', true,
    'already_deleted', false,
    'deleted_chat', true,
    'preserved_artifacts_count', v_preserved_artifacts,
    'preserved_attachments_count', v_preserved_attachments
  );
end $$;

do $$ declare f regprocedure; begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and proname in (
         'workspace_fork',
         'direct_complete',
         'direct_cancel_conversation_jobs',
         'direct_conversation_delete_preview',
         'direct_delete_confirmed_files',
         'direct_delete_conversation'
       )
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to authenticated', f);
  end loop;
end $$;
