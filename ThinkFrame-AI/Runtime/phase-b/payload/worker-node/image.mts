import {ConnectorError} from "./connector.mts";
const MAX_IMAGE_BYTES=1048576, MAX_IMAGE_SIDE=1024;
export function validateVisionJpeg(bytes: Uint8Array): void {
  const fail = () => { throw new ConnectorError("invalid_image", "Invalid or oversized prepared JPEG. Reattach the image."); };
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

