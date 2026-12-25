// What the world costs near a place: node tools/tile_cost.mjs FILES.glb... -- X,Y [X,Y ...] [--reach 350]
// Prints the triangles and draws of every mesh with any part within reach, for each place, and each file's own totals with --files.
import { readFileSync } from 'node:fs';

const args = process.argv.slice(2);
const split = args.indexOf('--');
const files = args.slice(0, split < 0 ? undefined : split).filter((a) => a.endsWith('.glb'));
const rest = split < 0 ? [] : args.slice(split + 1);
const at = rest.indexOf('--reach');
const reach = at < 0 ? 350 : Number(rest[at + 1]);
const places = rest.filter((a) => /^-?[\d.]+,-?[\d.]+$/.test(a)).map((a) => a.split(',').map(Number));

/** A mesh's box on the map, from the file's header alone. Quantised positions are scaled by the node. */
export function meshes(file) {
  const bytes = readFileSync(file);
  const { nodes, meshes, accessors, materials } = JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)).toString());
  return nodes.filter((n) => n.mesh !== undefined).flatMap((node) => meshes[node.mesh].primitives.map((p) => {
    const { min, max, normalized, componentType } = accessors[p.attributes.POSITION];
    const unit = normalized ? { 5122: 32767, 5123: 65535 }[componentType] : 1;
    const [s, t] = [node.scale ?? [1, 1, 1], node.translation ?? [0, 0, 0]];
    const place = (v, k) => (v[k] / unit) * s[k] + t[k];
    return { material: materials[p.material].name, triangles: accessors[p.indices].count / 3, x0: place(min, 0), x1: place(max, 0), y0: -place(max, 2), y1: -place(min, 2) };
  }));
}

const all = files.map((file) => ({ file, list: meshes(file) }));
if (args.includes('--files')) for (const { file, list } of all) console.log(file.split('/').at(-1), list.reduce((n, m) => n + m.triangles, 0), 'triangles', list.length, 'draws', (readFileSync(file).length / 1e6).toFixed(2), 'MB');
const every = all.flatMap((f) => f.list);
for (const [x, y] of places) {
  const near = every.filter((m) => Math.hypot(Math.max(m.x0 - x, 0, x - m.x1), Math.max(m.y0 - y, 0, y - m.y1)) < reach);
  const by = {};
  for (const m of near) by[m.material] = (by[m.material] ?? 0) + m.triangles;
  console.log(`${x},${y}`, near.reduce((n, m) => n + m.triangles, 0), 'triangles', near.length, 'draws', JSON.stringify(Object.fromEntries(Object.entries(by).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, Math.round(v / 1000)]))));
}
