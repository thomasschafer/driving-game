import * as THREE from 'three/webgpu';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import { DETAIL_LAYER } from '../render/layers';
import { streetMaterials } from './materials';

/** Metres beyond which small things aren't worth drawing. */
const VISIBLE_TO: Record<string, number> = { inside: 75, lamp: 90, sign: 130, metal: 150, wood: 160, marking: 160, plain: 210, shopglass: 220 };

export interface Street {
  readonly root: THREE.Group;
  /** Hide details too far from the camera to see. */
  update(camera: THREE.Vector3): void;
}

/** Load the street model and give each surface its material. */
export async function loadStreet(assets: Assets, quality: Quality, surroundings: THREE.Texture): Promise<Street> {
  const [{ scene }, library] = await Promise.all([assets.model('street.glb'), streetMaterials(assets, quality, surroundings)]);
  const fading: { mesh: THREE.Mesh; sphere: THREE.Sphere; limit: number }[] = [];
  scene.updateMatrixWorld(true);
  scene.traverse((o: THREE.Object3D) => {
    if (!(o instanceof THREE.Mesh)) return;
    const name = (o.material as THREE.Material).name;
    const material = library[name];
    if (!material) throw new Error(`No street material called "${name}"`);
    o.material = material;
    // Buildings are hollow shells, so both sides of a wall have to stop the sun.
    material.shadowSide = THREE.DoubleSide;
    o.castShadow = !NO_SHADOW.has(name);
    o.receiveShadow = true;
    if (DETAIL.has(name) || (!quality.effects && name === 'plain')) o.layers.set(DETAIL_LAYER);
    o.matrixAutoUpdate = false;
    const limit = VISIBLE_TO[name];
    if (limit === undefined) return;
    const geometry = o.geometry as THREE.BufferGeometry;
    geometry.computeBoundingSphere();
    fading.push({ mesh: o, sphere: geometry.boundingSphere!.clone().applyMatrix4(o.matrixWorld), limit: limit * quality.detailRange });
  });
  return {
    root: scene,
    update(camera) {
      for (const { mesh, sphere, limit } of fading) mesh.visible = sphere.center.distanceTo(camera) - sphere.radius < limit;
    },
  };
}

/** Too small to matter in reflections or shadows. */
const DETAIL = new Set(['inside', 'lamp', 'sign', 'marking', 'wood', 'shopglass', 'lantern', 'under']);
const NO_SHADOW = new Set(['shopglass', 'lamp', 'sign', 'marking', 'under', 'field', 'asphalt', 'setts', 'grass', 'asphalt_old']);
