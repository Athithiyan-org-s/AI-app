-- Tool calling & generated file artifacts: private user-isolated bucket,
-- persistent artifact & tool telemetry tables, storage quotas, and atomic message binding.

insert into storage.buckets(id, name, public, file_size_limit)
values ('workspace-artifacts', 'workspace-artifacts', false, 10485760)
on conflict (id) do update
  set public = false,
      file_size_limit = 10485760;

drop policy if exists workspace_artifacts_select on storage.objects;
create policy workspace_artifacts_select on storage.objects
  for select to authenticated
  using (
    bucket_id = 'workspace-artifacts'
    and (storage.foldername(name))[1] = (select auth.uid())::text
  );

drop policy if exists workspace_artifacts_insert on storage.objects;
create policy workspace_artifacts_insert on storage.objects
  for insert to authenticated
  with check (
    bucket_id = 'workspace-artifacts'
    and (storage.foldername(name))[1] = (select auth.uid())::text
  );

drop policy if exists workspace_artifacts_delete on storage.objects;
create policy workspace_artifacts_delete on storage.objects
  for delete to authenticated
  using (
    bucket_id = 'workspace-artifacts'
    and (storage.foldername(name))[1] = (select auth.uid())::text
  );

create table if not exists public.artifacts (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users on delete cascade,
  conversation_id uuid not null,
  message_id uuid,
  job_id uuid references public.generation_jobs(id) on delete set null,
  tool_name text not null check (tool_name ~ '^generate_[a-z0-9_]{1,40}$'),
  format text not null check (format in ('pdf', 'docx', 'xlsx', 'pptx', 'csv', 'txt', 'md', 'json')),
  filename text not null check (
    length(filename) between 1 and 180
    and filename !~ '[/\\]'
    and filename not like '.%'
  ),
  mime_type text not null check (
    mime_type in (
      'application/pdf',
      'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
      'application/vnd.openxmlformats-officedocument.presentationml.presentation',
      'text/csv',
      'text/plain',
      'text/markdown',
      'application/json'
    )
  ),
  storage_bucket text not null default 'workspace-artifacts' check (storage_bucket = 'workspace-artifacts'),
  storage_path text not null unique,
  size_bytes integer not null check (size_bytes between 1 and 10485760),
  page_count integer check (page_count is null or page_count >= 1),
  sha256 text not null check (length(sha256) = 64),
  status text not null default 'ready' check (status in ('generating', 'ready', 'failed')),
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default clock_timestamp(),
  unique (owner_id, id),
  foreign key (owner_id, conversation_id) references public.conversations(owner_id, id) on delete cascade,
  foreign key (owner_id, message_id) references public.messages(owner_id, id) on delete cascade
);

create index if not exists artifacts_conv_created on public.artifacts(conversation_id, created_at, id);
create index if not exists artifacts_owner_created on public.artifacts(owner_id, created_at desc);
create unique index if not exists artifacts_unique_job_tool on public.artifacts(job_id, tool_name) where job_id is not null;

create table if not exists public.tool_executions (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users on delete cascade,
  job_id uuid references public.generation_jobs(id) on delete set null,
  conversation_id uuid not null,
  tool_name text not null check (tool_name ~ '^[a-z0-9_]{1,64}$'),
  status text not null check (status in ('running', 'succeeded', 'failed', 'cancelled')),
  args_summary jsonb not null default '{}'::jsonb,
  artifact_id uuid references public.artifacts(id) on delete set null,
  error_code text,
  error_message text,
  render_ms integer,
  upload_ms integer,
  created_at timestamptz not null default clock_timestamp(),
  foreign key (owner_id, conversation_id) references public.conversations(owner_id, id) on delete cascade
);

create index if not exists tool_executions_owner_recent on public.tool_executions(owner_id, created_at desc);

alter table public.artifacts enable row level security;
revoke all on public.artifacts from public, anon, authenticated;
grant select, delete on public.artifacts to authenticated;
drop policy if exists owner_read on public.artifacts;
create policy owner_read on public.artifacts for select to authenticated using (owner_id = (select auth.uid()));
drop policy if exists owner_delete on public.artifacts;
create policy owner_delete on public.artifacts for delete to authenticated using (owner_id = (select auth.uid()));

alter table public.tool_executions enable row level security;
revoke all on public.tool_executions from public, anon, authenticated;
grant select on public.tool_executions to authenticated;
drop policy if exists owner_read on public.tool_executions;
create policy owner_read on public.tool_executions for select to authenticated using (owner_id = (select auth.uid()));

create or replace function public.direct_register_artifact(
  p_artifact_id uuid,
  p_conversation uuid,
  p_job uuid,
  p_tool_name text,
  p_format text,
  p_filename text,
  p_mime_type text,
  p_storage_path text,
  p_size_bytes integer,
  p_page_count integer default null,
  p_sha256 text default '',
  p_metadata jsonb default '{}'::jsonb,
  p_render_ms integer default null,
  p_upload_ms integer default null
) returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
  v_total_bytes bigint;
  v_total_count bigint;
  v_row public.artifacts;
begin
  if u is null then
    raise exception 'Authentication required';
  end if;
  if p_artifact_id is null or p_conversation is null then
    raise exception 'Invalid artifact request';
  end if;
  if p_storage_path is null or p_storage_path not like (u::text || '/%') then
    raise exception 'Invalid storage path';
  end if;
  if pg_column_size(coalesce(p_metadata, '{}'::jsonb)) > 8192 then
    raise exception 'Artifact metadata limit';
  end if;

  perform 1 from public.conversations where id = p_conversation and owner_id = u;
  if not found then
    raise exception 'Conversation unavailable';
  end if;

  if p_job is not null then
    perform 1 from public.generation_jobs where id = p_job and owner_id = u;
    if not found then
      raise exception 'Job unavailable';
    end if;
  end if;

  perform pg_advisory_xact_lock(hashtextextended(u::text || ':artifacts', 0));

  select coalesce(sum(size_bytes), 0), count(*)
    into v_total_bytes, v_total_count
    from public.artifacts
   where owner_id = u and status = 'ready';

  if v_total_count >= 100 or (v_total_bytes + coalesce(p_size_bytes, 0)) > 52428800 then
    raise exception 'Storage quota exceeded';
  end if;

  insert into public.artifacts (
    id, owner_id, conversation_id, job_id, tool_name, format, filename,
    mime_type, storage_bucket, storage_path, size_bytes, page_count, sha256, status, metadata
  ) values (
    p_artifact_id, u, p_conversation, p_job, p_tool_name, p_format, p_filename,
    p_mime_type, 'workspace-artifacts', p_storage_path, p_size_bytes, p_page_count, p_sha256, 'ready',
    coalesce(p_metadata, '{}'::jsonb)
  )
  on conflict (job_id, tool_name) where job_id is not null do update
    set filename = excluded.filename,
        size_bytes = excluded.size_bytes,
        page_count = excluded.page_count,
        sha256 = excluded.sha256,
        metadata = excluded.metadata,
        status = 'ready'
  returning * into v_row;

  insert into public.tool_executions (
    owner_id, job_id, conversation_id, tool_name, status, args_summary, artifact_id, render_ms, upload_ms
  ) values (
    u, p_job, p_conversation, p_tool_name, 'succeeded', coalesce(p_metadata, '{}'::jsonb), v_row.id, p_render_ms, p_upload_ms
  );

  insert into public.audit_logs(owner_id, action) values (u, 'tool.' || p_tool_name);

  return jsonb_build_object(
    'id', v_row.id,
    'conversation_id', v_row.conversation_id,
    'message_id', v_row.message_id,
    'job_id', v_row.job_id,
    'tool_name', v_row.tool_name,
    'format', v_row.format,
    'filename', v_row.filename,
    'mime_type', v_row.mime_type,
    'storage_bucket', v_row.storage_bucket,
    'storage_path', v_row.storage_path,
    'size_bytes', v_row.size_bytes,
    'page_count', v_row.page_count,
    'sha256', v_row.sha256,
    'status', v_row.status,
    'metadata', v_row.metadata,
    'created_at', v_row.created_at
  );
end $$;

create or replace function public.direct_log_tool_failure(
  p_job uuid,
  p_conversation uuid,
  p_tool_name text,
  p_error_code text,
  p_error_message text,
  p_args_summary jsonb default '{}'::jsonb
) returns void
language plpgsql
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
begin
  if u is null or p_conversation is null then return; end if;
  perform 1 from public.conversations where id = p_conversation and owner_id = u;
  if not found then return; end if;
  insert into public.tool_executions (
    owner_id, job_id, conversation_id, tool_name, status, args_summary, error_code, error_message
  ) values (
    u, p_job, p_conversation, coalesce(nullif(p_tool_name, ''), 'generate_pdf'), 'failed',
    coalesce(p_args_summary, '{}'::jsonb), left(coalesce(p_error_code, 'tool_failed'), 64), left(coalesce(p_error_message, 'Tool execution failed.'), 500)
  );
end $$;

create or replace function public.direct_delete_artifact(p_artifact uuid)
returns jsonb
language plpgsql
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
  v_row public.artifacts;
begin
  if u is null then
    raise exception 'Authentication required';
  end if;
  delete from public.artifacts
   where id = p_artifact and owner_id = u
   returning * into v_row;
  if not found then
    raise exception 'Artifact unavailable';
  end if;
  return jsonb_build_object(
    'id', v_row.id,
    'storage_bucket', v_row.storage_bucket,
    'storage_path', v_row.storage_path
  );
end $$;

drop function if exists public.direct_complete(uuid, uuid, text, jsonb, boolean, jsonb, text);
drop function if exists public.direct_complete(uuid, uuid, text, jsonb, boolean, jsonb, text, boolean);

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
     set status = case when success then 'ready' else 'failed' end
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

do $$ declare f regprocedure; begin
  for f in
    select oid::regprocedure
      from pg_proc
     where pronamespace = 'public'::regnamespace
       and proname in ('direct_register_artifact', 'direct_log_tool_failure', 'direct_delete_artifact', 'direct_complete')
  loop
    execute format('revoke all on function %s from public, anon, authenticated', f);
    execute format('grant execute on function %s to authenticated', f);
  end loop;
end $$;

alter publication supabase_realtime add table public.artifacts;
