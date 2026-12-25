// Simplify, reorder and compress a GLB:
//   node tools/optimise.mjs IN OUT [maximum error in metres] [materials to simplify hard, comma separated] [error for *_far meshes]
//   node tools/optimise.mjs IN OUT --lit
// --lit is for the world's tiles. Walls and floors are cut up finely for the baked light to vary across them, and this takes out
// every corner that makes no difference to it.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { meshopt, prune, weld } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';

const lit = process.argv.includes('--lit');
const [input, output, errorArg = '0', coarseArg = '', farArg = '0'] = process.argv.slice(2).filter((a) => a !== '--lit');
await Promise.all([MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(input);
await doc.transform(weld());

const error = Number(errorArg);
const coarse = new Set(coarseArg.split(','));
/** The ground's outlines meet other surfaces, and other tiles, so their corners have to stay. */
const GROUND = new Set(['asphalt', 'asphalt_old', 'grass', 'setts', 'pavers', 'paving', 'under', 'water']);
/** How far a corner may move, in metres, and what a change in each other thing counts for: surface angle, light and texture coordinates. */
const [STRAY, ANGLE, LIGHT, TEXTURE] = [0.005, 0.12, 0.16, 0.5];

/** The corners worth keeping, given how the light falls. */
function thinned(prim, indices) {
  const count = prim.getAttribute('POSITION').getCount();
  const [normal, light, uv] = ['NORMAL', 'COLOR_1', 'TEXCOORD_0'].map((name) => prim.getAttribute(name).getArray());
  const others = new Float32Array(count * 8);
  for (let i = 0; i < count; i++) {
    others.set(normal.subarray(i * 3, i * 3 + 3), i * 8);
    others.set(light.subarray(i * 4, i * 4 + 3), i * 8 + 3);
    others.set(uv.subarray(i * 2, i * 2 + 2), i * 8 + 6);
  }
  const flags = ['ErrorAbsolute', ...(GROUND.has(prim.getMaterial().getName()) ? ['LockBorder'] : [])];
  const [kept] = MeshoptSimplifier.simplifyWithAttributes(indices, new Float32Array(prim.getAttribute('POSITION').getArray()), 3, others, 8, [ANGLE, ANGLE, ANGLE, LIGHT, LIGHT, LIGHT, TEXTURE, TEXTURE], null, 0, STRAY, flags);
  return new Uint32Array(kept);
}

let before = 0;
let after = 0;
for (const mesh of doc.getRoot().listMeshes()) {
  for (const prim of mesh.listPrimitives()) {
    const indices = new Uint32Array(prim.getIndices().getArray());
    before += indices.length / 3;
    if (lit) prim.getIndices().setArray(thinned(prim, indices));
    if (error > 0) {
      const positions = new Float32Array(prim.getAttribute('POSITION').getArray());
      const normals = new Float32Array(prim.getAttribute('NORMAL').getArray());
      const far = mesh.getName().endsWith('_far');
      const limit = far ? Number(farArg) : coarse.has(prim.getMaterial()?.getName()) ? error * 30 : error;
      const care = far ? 0.002 : 0.009; // How much a change in surface angle counts, in metres.
      const [kept] = MeshoptSimplifier.simplifyWithAttributes(indices, positions, 3, normals, 3, [care, care, care], null, 0, limit, ['ErrorAbsolute']);
      prim.getIndices().setArray(new Uint32Array(kept));
    }
    after += prim.getIndices().getCount() / 3;
  }
}
await doc.transform(prune({ keepAttributes: true }), meshopt({ encoder: MeshoptEncoder, level: 'high', quantizePosition: 16, quantizeNormal: 12, quantizeTexcoord: 16 }));
await io.write(output, doc);
console.log(`${before} -> ${after} triangles`);
