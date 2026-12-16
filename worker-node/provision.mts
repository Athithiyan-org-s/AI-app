// Local provisioning ONLY. The service role is never used by the runtime connector.
import {cloudOrigin} from './supabase-queue.mts';
const env=process.env;
try {
 const origin=cloudOrigin(env.SUPABASE_URL??'');
 if(!['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname))throw Error('local_provisioning_only');
 const key=env.SUPABASE_SERVICE_ROLE_KEY??'',ownerEmail=(env.TFM_OWNER_EMAIL??'').trim().toLowerCase(),email=(env.WORKER_EMAIL??'').trim().toLowerCase(),password=env.WORKER_PASSWORD??'';
 if(!key||!ownerEmail||!email||email===ownerEmail||password.length<12)throw Error('require_local_admin_key_distinct_emails_and_12_character_worker_password');
 const headers={apikey:key,Authorization:'Bearer '+key,'Content-Type':'application/json'};
 const req=async(path:string,body?:unknown)=>{
  const res=await fetch(origin+path,{method:body?'POST':'GET',headers,body:body?JSON.stringify(body):undefined,signal:AbortSignal.timeout(15000),redirect:'error'});
  if(!res.ok){await res.body?.cancel();throw Error('local_admin_http_'+res.status);}
  const t=await res.text();return t?JSON.parse(t):null;
 };
 const users:any[]=[];
 for(let page=1;page<=50;page++){
  const data=await req('/auth/v1/admin/users?page='+page+'&per_page=100');
  if(!Array.isArray(data?.users))throw Error('invalid_user_listing');
  users.push(...data.users);if(data.users.length<100)break;if(page===50)throw Error('user_listing_limit');
 }
 const owners=users.filter(u=>u.email?.toLowerCase()===ownerEmail);
 if(owners.length!==1)throw Error('owner_email_not_found_or_ambiguous');
 const owner=owners[0];let worker=users.find(u=>u.email?.toLowerCase()===email);
 if(worker){
  const rows=await req('/rest/v1/model_providers?select=owner_id,worker_uid&worker_uid=eq.'+encodeURIComponent(worker.id));
  if(!Array.isArray(rows)||rows.length!==1||rows[0].owner_id!==owner.id)throw Error('existing_worker_is_not_paired_to_this_owner_choose_another_email');
  console.log('Existing dedicated worker pairing verified. No account changes.');
 } else {
  worker=await req('/auth/v1/admin/users',{email,password,email_confirm:true});
  if(!worker?.id)throw Error('worker_creation_failed');
  await req('/rest/v1/model_providers',{owner_id:owner.id,worker_uid:worker.id});
  console.log('Dedicated local worker created and paired.');
 }
 console.log('Run the connector with its own credentials and the publishable key, not the service role.');
} catch(e){console.error('Provisioning stopped:',e instanceof Error?e.message:'unknown');process.exitCode=1;}
