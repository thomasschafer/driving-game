// Simplify, reorder and compress a GLB: node tools/optimise.mjs IN OUT [maximum error in metres] [materials to simplify hard, comma separated]
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { meshopt, prune, weld } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';

const [input, output, errorArg = '0', coarseArg = ''] = process.argv.slice(2);
await Promise.all([MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(input);
await doc.transform(weld());

const error = Number(errorArg);
const coarse = new Set(coarseArg.split(','));
let before = 0;
let after = 0;
for (const mesh of doc.getRoot().listMeshes()) {
  for (const prim of mesh.listPrimitives()) {
    const indices = new Uint32Array(prim.getIndices().getArray());
    before += indices.length / 3;
    if (error > 0) {
      const positions = new Float32Array(prim.getAttribute('POSITION').getArray());
      const normals = new Float32Array(prim.getAttribute('NORMAL').getArray());
      const limit = coarse.has(prim.getMaterial()?.getName()) ? error * 12 : error;
      const [kept] = MeshoptSimplifier.simplifyWithAttributes(indices, positions, 3, normals, 3, [0.02, 0.02, 0.02], null, 0, limit, ['ErrorAbsolute']);
      prim.getIndices().setArray(new Uint32Array(kept));
    }
    after += prim.getIndices().getCount() / 3;
  }
}
await doc.transform(prune({ keepAttributes: true }), meshopt({ encoder: MeshoptEncoder, level: 'high', quantizePosition: 16, quantizeNormal: 12, quantizeTexcoord: 16 }));
await io.write(output, doc);
console.log(`${before} -> ${after} triangles`);
