import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { EX90 } from '../car/spec';
import { Vehicle } from '../car/vehicle';
import { Ground, type GroundMeta } from './ground';

const ASSETS = new URL('../../public/assets/', import.meta.url);
const read = (file: string) => readFileSync(new URL(file, ASSETS));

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

const meta = JSON.parse(read('ground.json').toString()) as GroundMeta;
const heights = read('ground.bin');
const ground = new Ground(meta, new Uint16Array(heights.buffer.slice(heights.byteOffset, heights.byteOffset + heights.length)), kerbMap(read('kerb.png')));

describe('the built roads', () => {
  for (const [name, route] of Object.entries(meta.routes)) {
    it(`${name} can be driven end to end`, () => {
      const lengths = route.map(([x, y], i) => (i ? Math.hypot(x - route[i - 1]![0], y - route[i - 1]![1]) : 0));
      const total = lengths.reduce((a, b) => a + b, 0);
      const point = (s: number) => {
        let left = Math.max(0, Math.min(s, total - 0.01));
        for (let i = 1; i < route.length; i++) {
          if (left <= lengths[i]!) {
            const t = left / lengths[i]!;
            const [a, b] = [route[i - 1]!, route[i]!];
            return { x: a[0] + (b[0] - a[0]) * t, y: a[1] + (b[1] - a[1]) * t };
          }
          left -= lengths[i]!;
        }
        throw new Error('Ran off the route');
      };
      const [from, ahead] = [point(6), point(8)];
      const car = new Vehicle(EX90, ground, { ...from, heading: Math.atan2(ahead.y - from.y, ahead.x - from.x) });
      let along = 6;
      let dodge = 0;
      let steepest = 0;
      let seconds = 0;
      let waiting = 0;
      let backing = 0;
      for (; along < total - 8 && seconds < 600; seconds += 1 / 60) {
        while (along < total - 8 && Math.hypot(point(along).x - car.x, point(along).y - car.y) > Math.hypot(point(along + 0.5).x - car.x, point(along + 0.5).y - car.y)) along += 0.5;
        // Aim down the road, moving over for parked cars as a driver would.
        const direction = (s: number) => Math.atan2(point(s + 1).y - point(s).y, point(s + 1).x - point(s).x);
        const bend = Math.abs(Math.sin((direction(along + 9) - direction(along)) / 2));
        const look = 7 - Math.min(bend * 4, 3);
        const [near, far] = [point(along + look), point(along + look + 2)];
        const across = Math.atan2(far.y - near.y, far.x - near.x) + Math.PI / 2;
        const free = (offset: number, distance: number) => {
          const p = point(along + distance);
          const [x, y] = [p.x + Math.cos(across) * offset, p.y + Math.sin(across) * offset];
          let gap = Infinity;
          for (const [x1, y1, x2, y2] of ground.wallsNear(x, y)) {
            const [wx, wy] = [x2 - x1, y2 - y1];
            const t = Math.max(0, Math.min(1, ((x - x1) * wx + (y - y1) * wy) / Math.max(wx * wx + wy * wy, 1e-6)));
            gap = Math.min(gap, Math.hypot(x - x1 - t * wx, y - y1 - t * wy));
          }
          return gap;
        };
        const score = (offset: number) => Math.min(...[3, 6, 9, 12].map((d) => Math.min(free(offset, d), 1.7))) - Math.abs(offset) * 0.12 - Math.abs(offset - dodge) * 0.05;
        const best = [-1.8, -1.5, -1.2, -0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8].reduce((a, b) => (score(b) > score(a) ? b : a));
        dodge += Math.max(-0.05, Math.min(0.05, best - dodge));
        const aim = { x: near.x + Math.cos(across) * dodge, y: near.y + Math.sin(across) * dodge };
        const bearing = Math.atan2(aim.y - car.y, aim.x - car.x) - car.heading;
        const error = Math.atan2(Math.sin(bearing), Math.cos(bearing));
        const wanted = Math.max(2, 8 - Math.abs(error) * 14 - bend * 8);
        // Nose against something: straighten up and back off, as in a three-point turn.
        waiting = car.speed < 0.15 ? waiting + 1 / 60 : 0;
        if (waiting > 1) backing = 1.8;
        if (backing > 0) {
          backing -= 1 / 60;
          car.update(1 / 60, { throttle: 0, brake: 0.6, steer: error > 0 ? -1 : 1, handbrake: false });
          continue;
        }
        car.update(1 / 60, { throttle: car.forward < wanted ? 0.35 : 0, brake: car.forward > wanted + 1.5 ? 0.3 : 0, steer: Math.max(-1, Math.min(1, error * 2.4)), handbrake: false });
        steepest = Math.max(steepest, Math.abs(car.pitch));
      }
      const where = `at ${along.toFixed(0)} of ${total.toFixed(0)} m, (${car.x.toFixed(1)}, ${car.y.toFixed(1)}), after ${seconds.toFixed(0)} s`;
      expect(along, `stuck ${where}`).toBeGreaterThan(total - 9);
      expect(steepest, `pitched too far ${where}`).toBeLessThan(0.22);
    });
  }
});
