// Simplify the parked cars' pieces and join them into few draws: node tools/car/pack_parked.mjs RAW.glb OUT.glb
// RAW holds one mesh per piece, named car:piece, whose second UV says which material each vertex joins. RAW.json beside it holds
// the materials' names and the limits for each piece.
import { readFileSync, statSync } from 'node:fs';
import { Document, NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { meshopt, weld } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';

const [input, output] = process.argv.slice(2);
const { drawn, limits, sizes } = JSON.parse(readFileSync(input.replace(/\.glb$/, '.json'), 'utf8'));
await Promise.all([MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder });
const raw = await io.read(input);
await raw.transform(weld());

const KEPT = { POSITION: 3, NORMAL: 3, COLOR_0: 4, TEXCOORD_0: 2 };
const nodes = new Map();
const counts = {};
for (const node of raw.getRoot().listNodes()) {
  const [car, piece] = node.getName().split(':');
  const limit = limits[piece];
  if (!limit) throw new Error(`No limits for "${piece}"`);
  const name = piece === 'far' ? `${car}_far` : piece === 'wheel' ? `wheel_${car}` : car;
  for (const prim of node.getMesh().listPrimitives()) {
    const get = (semantic) => {
      const found = prim.getAttribute(semantic);
      if (!found) throw new Error(`${node.getName()} has no ${semantic}`);
      return new Float32Array(found.getArray());
    };
    const [position, normal, colour, which] = [get('POSITION'), get('NORMAL'), get('COLOR_0'), get('TEXCOORD_1')];
    const care = piece === 'far' ? 0.02 : piece === 'cabin' ? 0.002 : 0.012; // How much a change in surface angle counts, in metres.
    const [index, error] = MeshoptSimplifier.simplifyWithAttributes(new Uint32Array(prim.getIndices().getArray()), position, 3, normal, 3, [care, care, care], null, limit[0] * 3, limit[1], piece === 'far' ? ['ErrorAbsolute', 'Prune'] : ['ErrorAbsolute']);
    (counts[name] ??= {})[piece] = `${prim.getIndices().getCount() / 3} -> ${index.length / 3} (${(error * 1000).toFixed(1)} mm)`;
    const sources = Object.keys(KEPT).map((semantic) => [semantic, semantic === 'COLOR_0' ? colour : get(semantic)]);
    for (let i = 0; i < index.length; i += 3) {
      const material = piece === 'far' ? 'far' : drawn[which[index[i] * 2]];
      const parts = nodes.get(name) ?? nodes.set(name, new Map()).get(name);
      const part = parts.get(material) ?? parts.set(material, { index: [], seen: new Map(), data: Object.fromEntries(Object.keys(KEPT).map((k) => [k, []])) }).get(material);
      for (let c = 0; c < 3; c++) {
        const key = `${piece}${index[i + c]}`;
        let at = part.seen.get(key);
        if (at === undefined) {
          at = part.seen.size;
          part.seen.set(key, at);
          for (const [semantic, from] of sources) for (let k = 0; k < KEPT[semantic]; k++) part.data[semantic].push(from[index[i + c] * KEPT[semantic] + k]);
        }
        part.index.push(at);
      }
    }
  }
}

const doc = new Document();
const buffer = doc.createBuffer();
const scene = doc.createScene();
const materials = new Map();
for (const [name, parts] of nodes) {
  const mesh = doc.createMesh(name);
  let total = 0;
  for (const [material, part] of parts) {
    if (!materials.has(material)) materials.set(material, doc.createMaterial(material));
    const prim = doc.createPrimitive().setMaterial(materials.get(material)).setIndices(doc.createAccessor().setType('SCALAR').setArray(new Uint32Array(part.index)).setBuffer(buffer));
    for (const [semantic, size] of Object.entries(KEPT)) {
      if (semantic === 'TEXCOORD_0' && (material === 'paint' || material === 'glass' || material === 'far')) continue;
      if (semantic === 'COLOR_0' && material === 'paint') continue;
      prim.setAttribute(semantic, doc.createAccessor().setType(size === 2 ? 'VEC2' : size === 3 ? 'VEC3' : 'VEC4').setArray(new Float32Array(part.data[semantic])).setBuffer(buffer));
    }
    mesh.addPrimitive(prim);
    total += part.index.length / 3;
  }
  scene.addChild(doc.createNode(name).setMesh(mesh).setExtras(sizes[name] ?? {}));
  console.log(name, total, [...parts].map(([k, p]) => `${k} ${p.index.length / 3}`).join(', '), JSON.stringify(counts[name]));
}
await doc.transform(meshopt({ encoder: MeshoptEncoder, level: 'high', quantizePosition: 16, quantizeNormal: 12, quantizeTexcoord: 12 }));
await io.write(output, doc);
console.log(`${(statSync(output).size / 1e6).toFixed(2)} MB`);
