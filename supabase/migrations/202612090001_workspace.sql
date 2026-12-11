create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create table public.profiles (
 owner_id uuid primary key default auth.uid() references auth.users on delete cascade,
 display_name text not null default '' check(length(display_name)<=80)
);
create table public.user_preferences (
 owner_id uuid primary key default auth.uid() references auth.users on delete cascade,
 appearance text not null default 'system' check(appearance in ('light','system','dark')),
 memory_enabled boolean not null default false
);
create table public.projects (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null default auth.uid() references auth.users on delete cascade,
 name text not null check(length(name) between 1 and 100), unique(owner_id,id)
);
create table public.conversations (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null default auth.uid() references auth.users on delete cascade,
 project_id uuid, title text not null default 'New chat' check(length(title) between 1 and 100),
 pinned boolean not null default false, summary text,
 created_at timestamptz not null default now(), updated_at timestamptz not null default now(),
 unique(owner_id,id), foreign key(owner_id,project_id) references public.projects(owner_id,id) on delete restrict
);
create table public.messages (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null default auth.uid(), conversation_id uuid not null,
 role text not null check(role in ('user','assistant')), content text not null check(length(content)<=131072),
 created_at timestamptz not null default clock_timestamp(), unique(owner_id,id),
 foreign key(owner_id,conversation_id) references public.conversations(owner_id,id) on delete cascade
);
create table public.message_revisions (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null default auth.uid(), message_id uuid not null,
 content text not null, created_at timestamptz not null default now(),
 foreign key(owner_id,message_id) references public.messages(owner_id,id) on delete cascade
);
create table public.model_providers (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null references auth.users on delete cascade,
 worker_uid uuid not null unique references auth.users on delete cascade, last_seen timestamptz, unique(owner_id,id), check(owner_id<>worker_uid)
);
create table public.ai_models (
 owner_id uuid not null, provider_id uuid not null, name text not null check(length(name) between 1 and 256),
 primary key(provider_id,name), foreign key(owner_id,provider_id) references public.model_providers(owner_id,id) on delete cascade
);
create table public.attachments (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null default auth.uid() references auth.users on delete cascade,
 name text not null check(length(name) between 1 and 255), bytes integer not null check(bytes between 1 and 5242880),
 unique(owner_id,id)
);
create table public.documents (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null default auth.uid(), attachment_id uuid not null unique,
 status text not null default 'queued' check(status in ('queued','ready','failed')), unique(owner_id,id),
 foreign key(owner_id,attachment_id) references public.attachments(owner_id,id) on delete cascade
);
create table public.document_chunks (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null, document_id uuid not null, ordinal integer not null,
 content text not null check(length(content)<=12000), embedding extensions.vector(768), embedding_model text not null,
 unique(document_id,ordinal), foreign key(owner_id,document_id) references public.documents(owner_id,id) on delete cascade
);
create table public.memories (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null default auth.uid() references auth.users on delete cascade,
 content text not null check(length(content) between 1 and 4000), embedding extensions.vector(768), embedding_model text,
 updated_at timestamptz not null default now()
);
create table public.generation_jobs (
 id uuid primary key default gen_random_uuid(), owner_id uuid not null, provider_id uuid not null, conversation_id uuid,
 document_id uuid, target_id uuid, model text not null, kind text not null check(kind in ('chat','retry','summary','document')),
 status text not null default 'queued' check(status in ('queued','running','done','failed','cancelled')),
 attempt integer not null default 0, lease uuid, expires_at timestamptz, created_at timestamptz not null default now(),
 unique(owner_id,id), foreign key(owner_id,provider_id) references public.model_providers(owner_id,id),
 foreign key(owner_id,conversation_id) references public.conversations(owner_id,id) on delete cascade,
 foreign key(owner_id,document_id) references public.documents(owner_id,id) on delete cascade,
 foreign key(owner_id,target_id) references public.messages(owner_id,id) on delete cascade
);
create unique index one_active_generation on public.generation_jobs(conversation_id) where status in ('queued','running');
create table public.generation_events (
 id bigint generated always as identity primary key, owner_id uuid not null, job_id uuid not null, attempt integer not null,
 delta text not null check(length(delta)<=131072), created_at timestamptz not null default now(),
 foreign key(owner_id,job_id) references public.generation_jobs(owner_id,id) on delete cascade
);
create table public.usage_logs (
 job_id uuid primary key, owner_id uuid not null, model text not null, metrics jsonb not null, created_at timestamptz not null default now(),
 foreign key(owner_id,job_id) references public.generation_jobs(owner_id,id) on delete cascade
);
create table public.audit_logs (
 id bigint generated always as identity primary key, owner_id uuid not null references auth.users on delete cascade,
 action text not null, created_at timestamptz not null default now()
);
create index conversations_recent on public.conversations(owner_id,updated_at desc);
create index message_history on public.messages(conversation_id,created_at,id);
create index job_claim on public.generation_jobs(provider_id,status,created_at);
create index event_cursor on public.generation_events(job_id,attempt,id);
create index chunks_owner on public.document_chunks(owner_id,embedding_model);
create index memory_owner on public.memories(owner_id,embedding_model);
do $$
declare t text;
begin
 foreach t in array array['profiles','user_preferences','projects','conversations','messages','message_revisions','model_providers','ai_models','attachments','documents','document_chunks','memories','generation_jobs','generation_events','usage_logs','audit_logs'] loop
  execute format('alter table public.%I enable row level security',t);
  execute format('revoke all on public.%I from public,anon,authenticated',t);
  execute format('grant select on public.%I to authenticated',t);
  execute format('create policy owner_read on public.%I for select to authenticated using(owner_id=(select auth.uid()))',t);
 end loop;
 foreach t in array array['profiles','user_preferences','projects','conversations','attachments','memories'] loop
  execute format('create policy owner_insert on public.%I for insert to authenticated with check(owner_id=(select auth.uid()))',t);
  execute format('create policy owner_update on public.%I for update to authenticated using(owner_id=(select auth.uid())) with check(owner_id=(select auth.uid()))',t);
  execute format('create policy owner_delete on public.%I for delete to authenticated using(owner_id=(select auth.uid()))',t);
 end loop;
end $$;
grant insert(owner_id,display_name),update(display_name) on public.profiles to authenticated;
grant insert(owner_id,appearance,memory_enabled),update(appearance,memory_enabled) on public.user_preferences to authenticated;
grant insert(name),update(name),delete on public.projects to authenticated;
grant insert(title,project_id),update(title,project_id,pinned),delete on public.conversations to authenticated;
grant insert(name,bytes) on public.attachments to authenticated;
grant insert(content),update(content),delete on public.memories to authenticated;
create function public.reset_memory_embedding() returns trigger language plpgsql set search_path='' as $$
begin new.embedding=null; new.embedding_model=null; new.updated_at=now(); return new; end $$;
create trigger memory_changed before update of content on public.memories for each row execute function public.reset_memory_embedding();

insert into storage.buckets(id,name,public,file_size_limit) values ('workspace-files','workspace-files',false,5242880);
create policy workspace_upload on storage.objects for insert to authenticated with check (
 bucket_id='workspace-files' and exists(select 1 from public.attachments a where a.owner_id=(select auth.uid()) and storage.objects.name=a.owner_id::text||'/'||a.id::text)
);
create policy workspace_download on storage.objects for select to authenticated using (
 bucket_id='workspace-files' and (storage.foldername(name))[1]=(select auth.uid())::text
);
alter publication supabase_realtime add table public.conversations,public.messages,public.generation_events,public.generation_jobs,public.model_providers,public.ai_models,public.documents;
