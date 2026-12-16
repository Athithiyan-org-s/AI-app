-- Remove legacy 5-arg direct_context overload causing PostgREST PGRST203 ambiguity
-- and fix schema-qualified pgvector operator(extensions.<=>) inside SET search_path = ''.

drop function if exists public.direct_context(uuid, uuid, text, extensions.vector, text);
drop function if exists public.direct_context(uuid, uuid, text, text, text, boolean);

create or replace function public.direct_context(
  job uuid,
  ticket uuid,
  query_text text,
  query_vector text default null,
  version text default null,
  p_personalize boolean default true
) returns table(source text, content text, rank double precision)
language plpgsql
stable
security definer
set search_path = ''
as $$
declare
  u uuid = auth.uid();
  use_memories boolean;
  vec extensions.vector(768);
begin
  if u is null or not exists (
    select 1 from public.generation_jobs g
     where g.id = job
       and g.owner_id = u
       and g.execution_mode = 'direct'
       and g.lease = ticket
       and g.status = 'running'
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
    select 'document'::text as source,
           c.content,
           case when vec is not null and c.embedding is not null and c.embedding_model = version
                then 1.0 - (c.embedding operator(extensions.<=>) vec)
                else ts_rank(to_tsvector('english', c.content), websearch_to_tsquery('english', query_text))::double precision + 0.05
           end as rank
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
    select 'memory'::text as source,
           m.content,
           case when vec is not null and m.embedding is not null and m.embedding_model = version
                then 1.0 - (m.embedding operator(extensions.<=>) vec)
                else ts_rank(to_tsvector('english', m.content), websearch_to_tsquery('english', query_text))::double precision + 0.05
           end as rank
      from public.memories m
     where coalesce(use_memories, false)
       and m.owner_id = u
       and (
         (vec is not null and m.embedding is not null and m.embedding_model = version)
         or to_tsvector('english', m.content) @@ websearch_to_tsquery('english', query_text)
         or m.content ilike '%' || left(query_text, 40) || '%'
       )
     order by rank desc
     limit 4
  )
  order by rank desc
  limit 8;
end $$;
