insert into public.model_providers (owner_id, worker_uid)
select owner_account.id, worker_account.id
from auth.users as owner_account
cross join auth.users as worker_account
where owner_account.email = 'owner@example.test'
  and worker_account.email = 'worker@example.test'
on conflict (worker_uid) do nothing;

select owner_account.email as workspace_owner,
       worker_account.email as paired_worker
from public.model_providers as provider
join auth.users as owner_account on owner_account.id = provider.owner_id
join auth.users as worker_account on worker_account.id = provider.worker_uid
where worker_account.email = 'worker@example.test';