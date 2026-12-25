// Check built tiles against the agreement: node tools/check_world.mjs [I,J ...] [--points 4000] [--worst 5]
//   - the ground that's drawn is as high as the ground that's driven on, at random points
//   - neighbouring tiles have the same heights along their shared edge
//   - no tile, nor all of them, is over budget
// Points within a cell of a kerb are left out, as the game ramps kerbs over one cell, and so are buildings, the railway and rivers,
// which cars can't reach.
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { MeshoptDecoder } from 'meshoptimizer';

const args = process.argv.slice(2);
const option = (name, otherwise) => (args.includes(name) ? Number(args[args.indexOf(name) + 1]) : otherwise);
const [POINTS, WORST] = [option('--points', 4000), option('--worst', 5)];
const WORLD = new URL('../public/assets/world/', import.meta.url).pathname;
const [SIZE, N, M, CLOSE] = [256, 129, 513, 0.03];
// As in src/world/materials.ts.
const KNOWN = new Set(['asphalt', 'asphalt_old', 'cutout', 'decal', 'field', 'glass', 'grass', 'inside', 'lamp', 'lantern', 'marking', 'masonry', 'pavers', 'paving', 'setts', 'shopglass', 'sign', 'solid', 'under', 'water']);
const LAID = new Set(['asphalt', 'asphalt_old', 'grass', 'setts', 'pavers', 'paving']);
const given = args.filter((a) => /^-?\d+,-?\d+$/.test(a));
const tiles = given.length ? given : readdirSync(WORLD).filter((f) => /^-?\d+_-?\d+\.glb$/.test(f)).map((f) => f.slice(0, -4).replace('_', ','));
await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder });

function driven(i, j) {
  const name = `${WORLD}${i}_${j}`;
  if (!existsSync(`${name}.bin`)) return undefined;
  const bytes = readFileSync(`${name}.bin`);
  const { z } = JSON.parse(readFileSync(`${name}.json`));
  const heights = Float64Array.from({ length: N * N }, (_, k) => z + bytes.readUInt16LE(k * 2) * 0.001);
  const bit = (c, r) => (bytes[N * N * 2 + ((r * M + c) >> 3)] >> (7 - ((r * M + c) & 7))) & 1;
  const between = (at, size, u, v) => {
    const [c, r] = [Math.min(Math.floor(u), size - 2), Math.min(Math.floor(v), size - 2)];
    const [a, b] = [at(c, r) + (at(c + 1, r) - at(c, r)) * (u - c), at(c, r + 1) + (at(c + 1, r + 1) - at(c, r + 1)) * (u - c)];
    return a + (b - a) * (v - r);
  };
  return {
    heights,
    height: (x, y) => between((c, r) => heights[r * N + c], N, x / 2, y / 2) + between(bit, M, x * 2, y * 2) * 0.085,
    /** Whether a kerb runs within a cell of here. */
    kerb(x, y) {
      const [c, r] = [Math.floor(x * 2), Math.floor(y * 2)];
      let sum = 0;
      let count = 0;
      for (let k = Math.max(c - 1, 0); k <= Math.min(c + 2, M - 1); k++) for (let l = Math.max(r - 1, 0); l <= Math.min(r + 2, M - 1); l++) [sum, count] = [sum + bit(k, l), count + 1];
      return sum > 0 && sum < count;
    },
  };
}

/** Every triangle of ground, in tile coordinates, with a grid over them. */
async function drawn(i, j) {
  const doc = await io.read(`${WORLD}${i}_${j}.glb`);
  const [grid, all] = [new Map(), []];
  let [triangles, draws] = [0, 0];
  for (const node of doc.getRoot().listNodes()) {
    for (const prim of node.getMesh()?.listPrimitives() ?? []) {
      const index = prim.getIndices().getArray();
      triangles += index.length / 3;
      draws++;
      if (!KNOWN.has(prim.getMaterial().getName())) throw new Error(`${i},${j} uses a material that the game doesn't have: ${prim.getMaterial().getName()}`);
      if (!LAID.has(prim.getMaterial().getName())) continue;
      const position = prim.getAttribute('POSITION');
      const [m, p] = [node.getWorldMatrix(), []];
      const points = Array.from({ length: position.getCount() }, (_, k) => {
        position.getElement(k, p);
        return [m[0] * p[0] + m[12] - i * SIZE, -(m[10] * p[2] + m[14]) - j * SIZE, m[5] * p[1] + m[13]];
      });
      for (let k = 0; k < index.length; k += 3) {
        const t = [points[index[k]], points[index[k + 1]], points[index[k + 2]]];
        const id = all.push(t) - 1;
        const [xs, ys] = [t.map((q) => q[0]), t.map((q) => q[1])];
        for (let c = Math.floor(Math.min(...xs) / 4); c <= Math.floor(Math.max(...xs) / 4); c++)
          for (let r = Math.floor(Math.min(...ys) / 4); r <= Math.floor(Math.max(...ys) / 4); r++) {
            const key = c * 1000 + r;
            if (!grid.has(key)) grid.set(key, []);
            grid.get(key).push(id);
          }
      }
    }
  }
  const height = (x, y) => {
    let best = -Infinity;
    for (const id of grid.get(Math.floor(x / 4) * 1000 + Math.floor(y / 4)) ?? []) {
      const [a, b, c] = all[id];
      const d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
      const u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / d;
      const v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / d;
      if (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001) best = Math.max(best, u * a[2] + v * b[2] + (1 - u - v) * c[2]);
    }
    return best;
  };
  return { height, triangles, draws };
}

const survey = JSON.parse(readFileSync(new URL('../data/world.json', import.meta.url)));
const outlines = [...survey.buildings.map((b) => b.poly), ...survey.areas.filter((a) => a.tags.natural === 'water').map((a) => a.pts)];
const rails = survey.lines.filter((l) => l.tags.railway === 'rail').flatMap((l) => l.pts.slice(1).map((p, k) => [l.pts[k], p]));
const onTrack = (near, x, y) => near.some(([[ax, ay], [bx, by]]) => {
  const t = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)));
  return Math.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)) < 5.2;
});
const homes = outlines.map((poly) => {
  const [xs, ys] = [poly.map((p) => p[0]), poly.map((p) => p[1])];
  return { poly, x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
});
const indoors = (near, x, y) => near.some(({ poly, x0, x1, y0, y1 }) => {
  if (x < x0 || x > x1 || y < y0 || y > y1) return false;
  let inside = false;
  for (let k = 0, l = poly.length - 1; k < poly.length; l = k++) {
    const [[ax, ay], [bx, by]] = [poly[k], poly[l]];
    if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) inside = !inside;
  }
  return inside;
});

let seed = 1;
const random = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
let [failed, bytes, all, draws] = [0, 0, 0, 0];
for (const tile of tiles) {
  const [i, j] = tile.split(',').map(Number);
  const [ground, model] = [driven(i, j), await drawn(i, j)];
  const size = statSync(`${WORLD}${i}_${j}.glb`).size;
  [bytes, all, draws] = [bytes + size, all + model.triangles, draws + model.draws];
  const problems = [];
  if (size > 8e6) problems.push(`${(size / 1e6).toFixed(1)} MB`);
  if (model.triangles > 400_000) problems.push(`${model.triangles} triangles`);
  for (const [di, dj, mine, theirs] of [[1, 0, (k) => k * N + N - 1, (k) => k * N], [0, 1, (k) => (N - 1) * N + k, (k) => k]]) {
    const other = driven(i + di, j + dj);
    if (other && Array.from({ length: N }, (_, k) => Math.abs(ground.heights[mine(k)] - other.heights[theirs(k)])).some((d) => d > 1e-6)) problems.push(`edge differs from ${i + di},${j + dj}`);
  }
  const near = homes.filter((h) => h.x1 > i * SIZE && h.x0 < (i + 1) * SIZE && h.y1 > j * SIZE && h.y0 < (j + 1) * SIZE);
  const tracks = rails.filter(([a, b]) => Math.max(a[0], b[0]) > i * SIZE - 6 && Math.min(a[0], b[0]) < (i + 1) * SIZE + 6 && Math.max(a[1], b[1]) > j * SIZE - 6 && Math.min(a[1], b[1]) < (j + 1) * SIZE + 6);
  const off = [];
  let [tried, bare] = [0, 0];
  while (tried < POINTS) {
    const [x, y] = [random() * SIZE, random() * SIZE];
    tried++;
    if (ground.kerb(x, y) || indoors(near, x + i * SIZE, y + j * SIZE) || onTrack(tracks, x + i * SIZE, y + j * SIZE)) continue;
    const seen = model.height(x, y);
    if (seen === -Infinity) bare++;
    else if (Math.abs(seen - ground.height(x, y)) > CLOSE) off.push([seen - ground.height(x, y), x + i * SIZE, y + j * SIZE]);
  }
  off.sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]));
  if (off.length) problems.push(`${off.length} of ${POINTS} points are off, such as ${off.slice(0, WORST).map(([d, x, y]) => `${(d * 100).toFixed(0)} cm at ${x.toFixed(1)},${y.toFixed(1)}`).join('; ')}`);
  if (problems.length) failed++;
  if (problems.length || given.length) console.log(`${tile}: ${model.triangles} triangles, ${model.draws} draws, ${(size / 1e6).toFixed(2)} MB, ${((bare / POINTS) * 100).toFixed(0)}% without ground (buildings, water, railway) ${problems.join(' | ') || 'good'}`);
}
console.log(`${tiles.length} tiles, ${failed} with problems, ${(bytes / 1e6).toFixed(0)} MB, ${(all / 1e6).toFixed(1)} million triangles, ${draws} draws`);
process.exitCode = failed ? 1 : 0;
