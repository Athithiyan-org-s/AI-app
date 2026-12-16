// Local TFM image chat. Storage is accessed with the authenticated user's JWT.
import { OllamaError } from "./ollama.ts";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const REF = /\n\n\[TFM_IMAGE:([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\]$/i;
export const MAX_IMAGE_BYTES = 1048576;
export const MAX_IMAGE_SIDE = 1024;
export const VISION_MODELS = new Set(["qwen3-vl:4b-instruct", "qwen3-vl:8b-thinking"]);
export function imageRef(content: string): string | null { return REF.exec(content)?.[1] || null; }
export function stripImageRef(content: string): string { return content.replace(REF, ""); }
export function appendImageRef(content: string, id: string): string {
  if (!UUID.test(id) || /\[TFM_IMAGE:/i.test(content)) throw new OllamaError("invalid_image", 400, "Invalid image reference.");
  return content + "\n\n[TFM_IMAGE:" + id + "]";
}

// Only accept bounded baseline/progressive JPEGs, produced by the browser's canvas.
// This is a format/size guard, not a full decoder or malware scan.
export function validateVisionJpeg(bytes: Uint8Array): void {
  const fail = () => { throw new OllamaError("invalid_image", 400, "Invalid or oversized prepared JPEG. Reattach the image."); };
  if (bytes.length < 12 || bytes.length > MAX_IMAGE_BYTES || bytes[0] !== 255 || bytes[1] !== 216 ||
      bytes[bytes.length-2] !== 255 || bytes[bytes.length-1] !== 217) return fail();
  let p = 2;
  while (p + 4 < bytes.length) {
    if (bytes[p++] !== 255) return fail();
    while (p < bytes.length && bytes[p] === 255) p++;
    const marker = bytes[p++];
    if (marker === 0xda || marker === 0xd9 || marker === 0 || marker === 0xd8) return fail();
    if (p + 2 > bytes.length) return fail();
    const len = (bytes[p] << 8) | bytes[p+1];
    if (len < 2 || p + len > bytes.length) return fail();
    if (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) {
      if (len < 8 || bytes[p+2] !== 8) return fail();
      const h = (bytes[p+3] << 8) | bytes[p+4];
      const w = (bytes[p+5] << 8) | bytes[p+6];
      if (!w || !h || w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE || ![1,3].includes(bytes[p+7])) return fail();
      return;
    }
    p += len;
  }
  return fail();
}

export type VisionInput = { id: string; base64: string; question: string };
// The SDK client is intentionally structurally typed so the authorization flow is testable.
// deno-lint-ignore no-explicit-any
export async function loadVisionAttachment(db: any, userId: string, conversationId: string, id: string, question: string): Promise<VisionInput> {
  const unavailable = () => new OllamaError("image_unavailable", 404, "Image unavailable in this conversation. Reattach it.");
  if (!UUID.test(id) || !UUID.test(userId) || !UUID.test(conversationId)) throw unavailable();
  const { data: row, error } = await db.from("attachments").select("id,bytes,owner_id,conversation_id")
    .eq("id", id).eq("owner_id", userId).eq("conversation_id", conversationId).maybeSingle();
  if (error || !row || row.id !== id || row.owner_id !== userId || row.conversation_id !== conversationId) throw unavailable();
  const size = Number(row.bytes);
  if (!Number.isSafeInteger(size) || size < 1 || size > MAX_IMAGE_BYTES) throw new OllamaError("invalid_image", 400, "Image exceeds the 1 MB limit.");
  const { data: link, error: linkError } = await db.from("conversation_attachments").select("attachment_id")
    .eq("conversation_id", conversationId).eq("attachment_id", id).maybeSingle();
  if (linkError || !link || link.attachment_id !== id) throw unavailable();
  const { data: blob, error: downloadError } = await db.storage.from("workspace-files").download(userId + "/" + id);
  if (downloadError || !blob) throw unavailable();
  if (blob.size !== size || blob.size > MAX_IMAGE_BYTES) throw new OllamaError("invalid_image", 400, "Stored image size does not match the registered upload.");
  const bytes = new Uint8Array(await blob.arrayBuffer());
  validateVisionJpeg(bytes);
  // Bounded chunks avoid exceeding JS argument limits.
  let binary = "";
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return { id, question, base64: btoa(binary) };
}
