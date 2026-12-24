import * as THREE from 'three/webgpu';
import { cameraPosition, instanceIndex, mix, positionLocal, positionWorld, sin, texture, time, uv, vec2, vec3 } from 'three/tsl';
import { gltf } from '../render/loader';
import { fetchOk } from './ground';

/** [x, y, ground height, tree height, crown width] */
type Placement = readonly [number, number, number, number, number];

/** Every tree the LIDAR found: detailed ones near the route, simple ones beyond. */
export async function loadTrees(base: string): Promise<THREE.Group> {
  const loader = new THREE.TextureLoader();
  const [{ scene }, places, leafMap, barkMap] = await Promise.all([
    gltf.loadAsync(`${base}/trees.glb`),
    fetchOk(`${base}/trees.json`).then((r) => r.json() as Promise<{ near: Placement[]; far: Placement[] }>),
    loader.loadAsync(`${base}/textures/leaves.webp`),
    loader.loadAsync(`${base}/textures/bark_c.webp`),
  ]);
  leafMap.colorSpace = barkMap.colorSpace = THREE.SRGBColorSpace;
  barkMap.wrapS = barkMap.wrapT = THREE.RepeatWrapping;
  leafMap.anisotropy = 4;

  const bark = new THREE.MeshStandardNodeMaterial({ roughness: 0.95 });
  bark.colorNode = texture(barkMap, uv().mul(vec2(1, 0.8))).rgb.mul(0.8);

  const leaves = new THREE.MeshStandardNodeMaterial({ roughness: 0.62, side: THREE.DoubleSide, alphaTest: 0.42 });
  const leaf = texture(leafMap, uv());
  // Each tree its own green, lighter towards the top of the crown, with light glowing through towards the sun.
  const own = instanceIndex.toFloat().mul(0.618).fract();
  const tone = mix(vec3(0.72, 0.86, 0.62), vec3(1.12, 1.02, 0.78), own);
  const depth = positionLocal.y.smoothstep(0.25, 0.95).mul(0.75).add(0.35);
  leaves.colorNode = leaf.rgb.mul(tone).mul(depth);
  leaves.opacityNode = leaf.a;
  const facing = positionWorld.sub(cameraPosition).normalize().dot(vec3(0.41, 0.74, 0.53)).max(0);
  leaves.emissiveNode = leaf.rgb.mul(tone).mul(depth).mul(facing.pow(2).mul(0.35).add(0.03));
  const sway = sin(time.mul(1.3).add(positionLocal.x.mul(9)).add(own.mul(30))).mul(0.004).mul(positionLocal.y);
  leaves.positionNode = positionLocal.add(vec3(sway, 0, sway.mul(0.6)));

  const group = new THREE.Group();
  const matrix = new THREE.Matrix4();
  const turn = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  for (const [kind, variants] of [['near', 3], ['far', 2]] as const) {
    for (let v = 0; v < variants; v++) {
      const model = scene.getObjectByName(`${kind}${v}`);
      if (!model) throw new Error(`trees.glb has no ${kind}${v}`);
      const mine = places[kind].filter((_, i) => i % variants === v);
      model.updateMatrixWorld(true);
      model.traverse((o: THREE.Object3D) => {
        if (!(o instanceof THREE.Mesh)) return;
        const geometry = dequantised(o.geometry as THREE.BufferGeometry, o.matrixWorld);
        const name = (o.material as THREE.Material).name;
        const mesh = new THREE.InstancedMesh(geometry, name === 'bark' ? bark : leaves, mine.length);
        mine.forEach(([x, y, z, height, width], i) => {
          turn.setFromAxisAngle(up, (x * 13.7 + y * 7.1) % 6.283);
          matrix.compose(new THREE.Vector3(x, z - 0.1, -y), turn, new THREE.Vector3(width / 0.7, height, width / 0.7));
          mesh.setMatrixAt(i, matrix);
        });
        mesh.castShadow = kind === 'near';
        mesh.receiveShadow = kind === 'near';
        mesh.frustumCulled = false;
        group.add(mesh);
      });
    }
  }
  return group;
}

/** Compressed models keep a scale on their node; bake it in, as instances replace the node's transform. */
function dequantised(source: THREE.BufferGeometry, transform: THREE.Matrix4): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setIndex(source.index);
  for (const name of ['position', 'normal', 'uv']) {
    const from = source.getAttribute(name);
    if (!from) throw new Error(`Tree model has no ${name}`);
    const values = new Float32Array(from.count * from.itemSize);
    for (let i = 0; i < from.count; i++) for (let c = 0; c < from.itemSize; c++) values[i * from.itemSize + c] = from.getComponent(i, c);
    geometry.setAttribute(name, new THREE.BufferAttribute(values, from.itemSize));
  }
  geometry.applyMatrix4(transform);
  return geometry;
}
