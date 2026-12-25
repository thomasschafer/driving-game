import * as THREE from 'three/webgpu';
import { attribute, cameraPosition, float, fract, mix, mx_noise_float, positionGeometry, positionLocal, positionWorld, screenCoordinate, sin, step, texture, time, uv, vec2, vec3 } from 'three/tsl';
import { dequantised, leafNormal } from '../render/geometry';
import type { Assets } from '../assets';
import type { Quality } from '../quality';

/** [x, y, ground height, tree height, crown width] */
type Placement = readonly [number, number, number, number, number];

/** The kinds of tree in tools/world/trees.py, and the kind that stands in for each from far away. */
const KINDS = { lime: 'lime', oak: 'lime', birch: 'birch', conifer: 'conifer', willow: 'willow', plum: 'plum' } as const;
type Kind = keyof typeof KINDS;
type Plan = Record<Kind, Placement[]>;
interface Placed {
  readonly kind: Kind;
  readonly at: Placement;
}
/** Metres within which trees near the route get their detailed model, and within which that applies even behind the camera. */
const DETAILED_TO = 85;
const ALL_ROUND = 30;
/** How much further away a detailed tree has to go before it's simplified again, so that none flickers between the two. */
const SLACK = 6;
/** Sizes of the blocks that simple trees are culled in, near the route and beyond it. */
const [NEAR_BLOCK, FAR_BLOCK] = [240, 400];

/**
 * 1 or 0 for each pixel, with fewer 1s the closer a leaf is to the camera and none within CLEAR metres, so that a crown the
 * camera ends up in thins out instead of filling the screen. Multiply it into an opacity that has an alpha test.
 */
const [CLEAR, WHOLE] = [1.5, 4.5];
const speckle = fract(fract(screenCoordinate.xy.dot(vec2(0.06711056, 0.00583715))).mul(52.9829189));
export const clearOfCamera = step(speckle.add(0.001), positionWorld.distance(cameraPosition).smoothstep(CLEAR, WHOLE).mul(1.002));

export interface Trees {
  readonly root: THREE.Group;
  update(camera: THREE.Camera): void;
}

/** Every tree the LIDAR found: detailed ones near the route, simple ones beyond. */
export async function loadTrees(assets: Assets, quality: Quality): Promise<Trees> {
  const [{ scene }, places, leafMap, barkMap] = await Promise.all([
    assets.model('trees.glb'),
    assets.json<{ near: Plan; far: Plan }>('trees.json'),
    assets.texture('textures/leaves', true),
    assets.texture('textures/bark_c', true),
  ]);
  barkMap.wrapS = barkMap.wrapT = THREE.RepeatWrapping;
  leafMap.anisotropy = 4;

  // Bark and leaves in one material, told apart by vertex colour, so that a whole tree is one draw.
  const material = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, alphaTest: 0.4 });
  const paint = attribute<'vec4'>('color', 'vec4');
  const isBark = paint.r;
  const openness = paint.b;
  const leaf = texture(leafMap, uv());
  const rough = texture(barkMap, uv().mul(vec2(2, 9))).rgb.mul(0.8);
  // Birches peel to white, with dark bands across and a dark foot.
  const bands = mx_noise_float(vec3(positionWorld.x.mul(2), positionWorld.y.mul(9), positionWorld.z.mul(2))).smoothstep(0.12, 0.4);
  const papery = mix(vec3(0.60, 0.58, 0.53), vec3(0.06, 0.055, 0.05), bands.max(positionGeometry.y.smoothstep(0.02, 0.09).oneMinus().mul(0.8)));
  const trunk = mix(rough, papery, paint.g);
  // Lighter towards the outside of the crown, with light glowing through towards the sun.
  const depth = openness.mul(0.85).add(0.3);
  const green = leaf.rgb.mul(depth);
  material.colorNode = mix(green, trunk, isBark);
  // Leaves shade each other from most of the sky.
  material.aoNode = mix(openness.mul(0.45).add(0.28), float(0.6), isBark);
  material.opacityNode = mix(leaf.a.mul(clearOfCamera), 1, isBark);
  // Leaves are lit as part of the whole crown, whichever way each card faces.
  material.normalNode = leafNormal;
  material.roughnessNode = mix(float(0.75), float(0.95), isBark);
  const facing = positionWorld.sub(cameraPosition).normalize().dot(vec3(0.41, 0.74, 0.53)).max(0);
  material.emissiveNode = green.mul(facing.pow(2).mul(0.35).add(0.03)).mul(isBark.oneMinus());
  const sway = sin(time.mul(1.3).add(positionGeometry.x.mul(9)).add(positionGeometry.z.mul(7))).mul(0.004).mul(positionGeometry.y).mul(isBark.oneMinus());
  material.positionNode = positionLocal.add(vec3(sway, 0, sway.mul(0.6)));

  scene.updateMatrixWorld(true);
  const model = (name: string) => {
    const mesh = scene.getObjectByName(name);
    if (!(mesh instanceof THREE.Mesh)) throw new Error(`trees.glb has no ${name}`);
    return dequantised(mesh.geometry as THREE.BufferGeometry, mesh.matrixWorld);
  };
  const kinds = Object.keys(KINDS) as Kind[];
  const nearModels = new Map(kinds.map((kind) => [kind, model(`near_${kind}`)]));
  const farModels = new Map<Kind, THREE.BufferGeometry>(Object.values(KINDS).map((kind) => [kind, model(`far_${kind}`)]));

  const root = new THREE.Group();
  root.matrixWorldAutoUpdate = false;
  /** Room for some trees of one kind. */
  const grove = (geometry: THREE.BufferGeometry, room: number, shadows: boolean): THREE.InstancedMesh => {
    const mesh = new THREE.InstancedMesh(geometry, material, room);
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(room * 3).fill(1), 3);
    mesh.castShadow = mesh.receiveShadow = shadows;
    root.add(mesh);
    return mesh;
  };
  /** Simple trees, one mesh for each kind in a block. */
  const simple = (plan: Plan, size: number, shadows: boolean): Standing[] =>
    [...blocks(plan, size)].flatMap(([key, trees]) => {
      const mesh = grove(farModels.get(key.slice(0, key.indexOf(' ')) as Kind)!, trees.length, shadows);
      const standing = trees.map(({ kind, at }, slot) => {
        const matrix = placement(at);
        mesh.setMatrixAt(slot, matrix);
        mesh.setColorAt(slot, tone(at));
        return { kind, at, matrix, mesh, slot, detail: undefined };
      });
      mesh.computeBoundingSphere();
      return standing;
    });
  simple(places.far, FAR_BLOCK, false);
  const changing = simple(places.near, NEAR_BLOCK, true);

  // Each kind has one mesh of detailed trees, whose slots go to whichever trees are close. A tree keeps its slot while it's
  // close, because temporal anti-aliasing compares every slot with where it was in the last frame.
  const detailed = new Map(kinds.map((kind) => {
    const mesh = grove(nearModels.get(kind)!, Math.max(1, places.near[kind].length), true);
    mesh.frustumCulled = false;
    mesh.count = 0;
    return [kind, { mesh, free: [] as number[] }] as const;
  }));
  const ahead = new THREE.Vector3();
  const reach = DETAILED_TO * quality.treeRange;
  return {
    root,
    update(camera) {
      camera.getWorldDirection(ahead);
      for (const tree of changing) {
        const [dx, dz] = [tree.at[0] - camera.position.x, -tree.at[1] - camera.position.z];
        const gap = Math.hypot(dx, dz);
        const slack = tree.detail === undefined ? 0 : SLACK;
        const close = gap < ALL_ROUND + slack || (gap < reach + slack && dx * ahead.x + dz * ahead.z > gap * (tree.detail === undefined ? 0.2 : 0));
        if (close === (tree.detail !== undefined)) continue;
        const { mesh, free } = detailed.get(tree.kind)!;
        if (tree.detail === undefined) {
          tree.detail = free.pop() ?? mesh.count++;
          mesh.setMatrixAt(tree.detail, tree.matrix);
          mesh.setColorAt(tree.detail, tone(tree.at));
          mesh.instanceColor!.needsUpdate = true;
          tree.mesh.setMatrixAt(tree.slot, NOWHERE);
        } else {
          mesh.setMatrixAt(tree.detail, NOWHERE);
          free.push(tree.detail);
          tree.detail = undefined;
          tree.mesh.setMatrixAt(tree.slot, tree.matrix);
        }
        mesh.instanceMatrix.needsUpdate = tree.mesh.instanceMatrix.needsUpdate = true;
      }
    },
  };
}

/** A tree near the route: its place in a mesh of simple trees and, while it's close, in one of detailed trees. */
interface Standing extends Placed {
  readonly matrix: THREE.Matrix4;
  readonly mesh: THREE.InstancedMesh;
  readonly slot: number;
  detail: number | undefined;
}

/** Shrinks an instance to nothing. */
const NOWHERE = new THREE.Matrix4().makeScale(0, 0, 0);

/** Each tree's own green. */
function tone([x, y]: Placement): THREE.Color {
  const own = (((x * 0.618 + y * 0.387) % 1) + 1) % 1;
  return new THREE.Color(0.74 + 0.36 * own, 0.88 + 0.14 * own, 0.66 + 0.14 * own);
}

function placement([x, y, z, height, width]: Placement): THREE.Matrix4 {
  const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), (x * 13.7 + y * 7.1) % 6.283);
  return new THREE.Matrix4().compose(new THREE.Vector3(x, z - 0.1, -y), turn, new THREE.Vector3(width / 0.7, height, width / 0.7));
}

/** Trees by the kind they look like from far away and the square block of ground they're on, so that blocks out of view can be skipped. */
function blocks(plan: Plan, size: number): Map<string, Placed[]> {
  const found = new Map<string, Placed[]>();
  for (const kind of Object.keys(KINDS) as Kind[]) {
    for (const at of plan[kind]) {
      const key = `${KINDS[kind]} ${Math.floor(at[0] / size)},${Math.floor(at[1] / size)}`;
      const block = found.get(key);
      if (block) block.push({ kind, at });
      else found.set(key, [{ kind, at }]);
    }
  }
  return found;
}
