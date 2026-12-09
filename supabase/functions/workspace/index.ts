import { createClient } from "npm:@supabase/supabase-js@2.120.0";

const headers = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-client-info",
};
function reply(value: unknown, status = 200) {
  return Response.json(value, { status, headers });
}
Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response(null, { headers });
  if (req.method !== "POST") return reply({ error: "POST required" }, 405);
  const auth = req.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return reply({ error: "Sign in required" }, 401);
  const db = createClient(Deno.env.get("SUPABASE_URL")!, Deno.env.get("SUPABASE_ANON_KEY")!, {
    global: { headers: { Authorization: auth } }, auth: { persistSession: false },
  });
  const { data: { user }, error } = await db.auth.getUser(auth.slice(7));
  if (error || !user) return reply({ error: "Session expired" }, 401);
  try {
    const raw = await req.text();
    if (raw.length > 64000) return reply({error:"Request too large"},413);
    const b = JSON.parse(raw);
    if (!b || typeof b !== "object") return reply({error:"Invalid request"},400);
    let result;
    switch (b.action) {
      case "models":
        result = await db.from("ai_models").select("name,model_providers!inner(last_seen)").gt("model_providers.last_seen", new Date(Date.now()-120000).toISOString());
        break;
      case "chat": case "retry": case "summary": case "document":
        result = await db.rpc("workspace_submit",{kind:b.action,conversation:b.chat_id ?? null,selected_model:b.model,prompt:b.message ?? null,attachment:b.attachment ?? null}); break;
      case "cancel": result = await db.rpc("workspace_cancel",{job:b.job}); break;
      case "fork": result = await db.rpc("workspace_fork",{conversation:b.chat_id,before_id:b.before_id}); break;
      case "usage": result = await db.from("usage_logs").select("model,metrics,created_at").order("created_at",{ascending:false}).limit(100); break;
      default: return reply({error:"Unknown operation"},400);
    }
    if (result.error) return reply({error:"Operation unavailable. Check your worker, permissions, and usage limit."},409);
    return reply({data:result.data});
  } catch { return reply({error:"Invalid request"},400); }
});
