// Simplify and compress the player's car: node tools/car/slim.mjs IN OUT '{"material": [error, care], "default": [error, care]}'
// `error` is in metres. `care` is how many metres of error a change of one radian in the surface's angle counts as: glossy
// panels need a lot, or their reflections ripple.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { meshopt, prune, weld } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';

/** How many metres of error going from full light to none counts as. */
const SHADE_CARE = 0.008;

const [input, output, table] = process.argv.slice(2);
const limits = JSON.parse(table);
if (!limits.default) throw new Error('No default limits');
await Promise.all([MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(input);
const names = new Set(doc.getRoot().listMaterials().map((m) => m.getName()));
for (const name of Object.keys(limits)) if (name !== 'default' && !names.has(name)) throw new Error(`The model has no ${name}`);
await doc.transform(weld());
for (const mesh of doc.getRoot().listMeshes()) {
  for (const prim of mesh.listPrimitives()) {
    const [error, care] = limits[prim.getMaterial().getName()] ?? limits.default;
    const indices = new Uint32Array(prim.getIndices().getArray());
    const positions = new Float32Array(prim.getAttribute('POSITION').getArray());
    const normals = prim.getAttribute('NORMAL').getArray();
    const colours = prim.getAttribute('COLOR_0')?.getArray();
    // Each vertex's normal, then what occlusion.py baked there.
    const surface = new Float32Array((positions.length / 3) * 7);
    for (let i = 0; i < positions.length / 3; i++) surface.set([...normals.subarray(i * 3, i * 3 + 3), ...(colours?.subarray(i * 4, i * 4 + 4) ?? [])], i * 7);
    const [kept] = MeshoptSimplifier.simplifyWithAttributes(indices, positions, 3, surface, 7, [care, care, care, SHADE_CARE, SHADE_CARE / 2, SHADE_CARE / 2, SHADE_CARE / 2], null, 0, error, ['ErrorAbsolute']);
    prim.getIndices().setArray(new Uint32Array(kept));
  }
}
// Level "high" would cut normals to 8 bits whatever is asked for here, which makes every reflection ragged.
await doc.transform(prune({ keepAttributes: true }), meshopt({ encoder: MeshoptEncoder, level: 'medium', quantizePosition: 16, quantizeNormal: 14, quantizeTexcoord: 16 }));
await io.write(output, doc);
