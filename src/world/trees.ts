import * as THREE from 'three/webgpu';
import { attribute, cameraPosition, float, instanceIndex, mix, positionGeometry, positionLocal, positionWorld, sin, texture, time, uv, vec2, vec3 } from 'three/tsl';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';
import type { Quality } from '../quality';

/** [x, y, ground height, tree height, crown width] */
type Placement = readonly [number, number, number, number, number];

const NEAR_MODELS = ['near0', 'near1', 'near2'];
const FAR_MODELS = ['far0'];
/** Metres within which trees near the route get their detailed model. */
const DETAILED_TO = 85;

export interface Trees {
  readonly root: THREE.Group;
  update(camera: THREE.Vector3): void;
}

/** Every tree the LIDAR found: detailed ones near the route, simple ones beyond. */
export async function loadTrees(assets: Assets, quality: Quality): Promise<Trees> {
  const [{ scene }, places, leafMap, barkMap] = await Promise.all([
    assets.model('trees.glb'),
    assets.json<{ near: Placement[]; far: Placement[] }>('trees.json'),
    assets.texture('textures/leaves', true),
    assets.texture('textures/bark_c', true),
  ]);
  barkMap.wrapS = barkMap.wrapT = THREE.RepeatWrapping;
  leafMap.anisotropy = 4;

  // Bark and leaves in one material, told apart by vertex colour, so that a whole tree is one draw.
  const material = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, alphaTest: 0.4 });
  const isBark = attribute<'vec4'>('color', 'vec4').r;
  const leaf = texture(leafMap, uv());
  const trunk = texture(barkMap, uv().mul(vec2(1, 0.8))).rgb.mul(0.8);
  // Each tree its own green, lighter towards the top of the crown, with light glowing through towards the sun.
  const own = instanceIndex.toFloat().mul(0.618).fract();
  const tone = mix(vec3(0.72, 0.86, 0.62), vec3(1.12, 1.02, 0.78), own);
  const depth = positionGeometry.y.smoothstep(0.25, 0.95).mul(0.75).add(0.35);
  const green = leaf.rgb.mul(tone).mul(depth);
  material.colorNode = mix(green, trunk, isBark);
  // Leaves shade each other from most of the sky.
  material.aoNode = mix(positionGeometry.y.smoothstep(0.2, 1).mul(0.4).add(0.3), float(0.6), isBark);
  material.opacityNode = mix(leaf.a, 1, isBark);
  material.roughnessNode = mix(float(0.62), float(0.95), isBark);
  const facing = positionWorld.sub(cameraPosition).normalize().dot(vec3(0.41, 0.74, 0.53)).max(0);
  material.emissiveNode = green.mul(facing.pow(2).mul(0.35).add(0.03)).mul(isBark.oneMinus());
  const sway = sin(time.mul(1.3).add(positionGeometry.x.mul(9)).add(own.mul(30))).mul(0.004).mul(positionGeometry.y).mul(isBark.oneMinus());
  material.positionNode = positionLocal.add(vec3(sway, 0, sway.mul(0.6)));

  scene.updateMatrixWorld(true);
  const models = new Map([...NEAR_MODELS, ...FAR_MODELS].map((name) => {
    const mesh = scene.getObjectByName(name);
    if (!(mesh instanceof THREE.Mesh)) throw new Error(`trees.glb has no ${name}`);
    return [name, dequantised(mesh.geometry as THREE.BufferGeometry, mesh.matrixWorld)] as const;
  }));

  const root = new THREE.Group();
  root.matrixWorldAutoUpdate = false;
  /** One tree model standing at some of the places in a block. */
  const plant = (name: string, trees: readonly Placement[], shadows: boolean): THREE.InstancedMesh => {
    const mesh = new THREE.InstancedMesh(models.get(name)!, material, trees.length);
    trees.forEach((tree, i) => mesh.setMatrixAt(i, stand(tree)));
    mesh.castShadow = mesh.receiveShadow = shadows;
    mesh.computeBoundingSphere();
    root.add(mesh);
    return mesh;
  };

  const switching: { centre: THREE.Vector3; radius: number; near: THREE.Object3D[]; far: THREE.Object3D[] }[] = [];
  for (const trees of blocks(places.near, 56)) {
    const split = (names: readonly string[]) => names.flatMap((name, v) => {
      const mine = trees.filter((_, i) => i % names.length === v);
      return mine.length ? [plant(name, mine, true)] : [];
    });
    const sphere = new THREE.Box3().setFromPoints(trees.map(([x, y, z]) => new THREE.Vector3(x, z, -y))).getBoundingSphere(new THREE.Sphere());
    switching.push({ centre: sphere.center, radius: sphere.radius, near: split(NEAR_MODELS), far: split(FAR_MODELS) });
  }
  for (const trees of blocks(places.far, 160)) {
    FAR_MODELS.forEach((name, v) => {
      const mine = trees.filter((_, i) => i % FAR_MODELS.length === v);
      if (mine.length) plant(name, mine, false);
    });
  }
  return {
    root,
    update(camera) {
      for (const { centre, radius, near, far } of switching) {
        const close = centre.distanceTo(camera) - radius < DETAILED_TO * quality.detailRange;
        for (const g of near) g.visible = close;
        for (const g of far) g.visible = !close;
      }
    },
  };
}

function stand([x, y, z, height, width]: Placement): THREE.Matrix4 {
  const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), (x * 13.7 + y * 7.1) % 6.283);
  return new THREE.Matrix4().compose(new THREE.Vector3(x, z - 0.1, -y), turn, new THREE.Vector3(width / 0.7, height, width / 0.7));
}

/** Group trees by square blocks of ground, so that whole blocks can be skipped when they're out of view. */
function blocks(trees: readonly Placement[], size: number): Placement[][] {
  const found = new Map<string, Placement[]>();
  for (const tree of trees) {
    const key = `${Math.floor(tree[0] / size)},${Math.floor(tree[1] / size)}`;
    const block = found.get(key);
    if (block) block.push(tree);
    else found.set(key, [tree]);
  }
  return [...found.values()];
}
