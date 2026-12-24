/** Loads the built world from disk, for tests. */
import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import { Ground, type GroundMeta } from './ground';

const ASSETS = new URL('../../public/assets/', import.meta.url);
export const read = (file: string) => readFileSync(new URL(file, ASSETS));

/** Just enough PNG decoding for the 1-bit kerb map. */
function kerbMap(file: Buffer): Uint8Array {
  const chunks: Buffer[] = [];
  let [width, height] = [0, 0];
  for (let at = 8; at < file.length; ) {
    const size = file.readUInt32BE(at);
    const kind = file.toString('latin1', at + 4, at + 8);
    const body = file.subarray(at + 8, at + 8 + size);
    if (kind === 'IHDR') [width, height] = [body.readUInt32BE(0), body.readUInt32BE(4)];
    if (kind === 'IDAT') chunks.push(body);
    at += size + 12;
  }
  const raw = inflateSync(Buffer.concat(chunks));
  const stride = Math.ceil(width / 8);
  const rows = Buffer.alloc(stride * height);
  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)]!;
    for (let i = 0; i < stride; i++) {
      const left = i ? rows[y * stride + i - 1]! : 0;
      const up = y ? rows[(y - 1) * stride + i]! : 0;
      const corner = i && y ? rows[(y - 1) * stride + i - 1]! : 0;
      const p = left + up - corner;
      const [a, b, c] = [Math.abs(p - left), Math.abs(p - up), Math.abs(p - corner)];
      const guess = [0, left, up, (left + up) >> 1, a <= b && a <= c ? left : b <= c ? up : corner][filter]!;
      rows[y * stride + i] = raw[y * (stride + 1) + 1 + i]! + guess;
    }
    for (let x = 0; x < width; x++) out[y * width + x] = (rows[y * stride + (x >> 3)]! >> (7 - (x & 7))) & 1;
  }
  return out;
}

export const meta = JSON.parse(read('ground.json').toString()) as GroundMeta;
const heights = read('ground.bin');
export const ground = new Ground(meta, new Uint16Array(heights.buffer.slice(heights.byteOffset, heights.byteOffset + heights.length)), kerbMap(read('kerb.png')));
