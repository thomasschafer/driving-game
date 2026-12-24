import * as THREE from 'three/webgpu';
import { type Assets, LATER } from '../assets';
import type { Quality } from '../quality';
import { DETAIL_LAYER } from '../render/layers';
import { streetMaterials } from './materials';

/** Metres beyond which small things aren't worth drawing. */
const VISIBLE_TO: Record<string, number> = { asphalt_old: 420, grass: 520, under: 60, glass: 340, inside: 75, lamp: 90, sign: 130, marking: 160, cutout: 130, decal: 90, solid: 260, shopglass: 220 };

export interface Street {
  readonly root: THREE.Group;
  /** Load the rest of the drive, piece by piece. */
  loadRest(): Promise<void>;
  /** Hide details too far from the camera to see. */
  update(camera: THREE.Vector3): void;
}

/** Load the street model and give each surface its material. */
export async function loadStreet(assets: Assets, quality: Quality, surroundings: THREE.Texture): Promise<Street> {
  const root = new THREE.Group();
  root.matrixWorldAutoUpdate = false;
  const fading: { mesh: THREE.Mesh; sphere: THREE.Sphere; limit: number }[] = [];
  const [town, backdrop, library] = await Promise.all([assets.model('street-town.glb'), assets.model('street-backdrop.glb'), streetMaterials(assets, quality, surroundings)]);
  const prepare = (o: THREE.Mesh) => {
    const name = (o.material as THREE.Material).name;
    const material = library[name];
    if (!material) throw new Error(`No street material called "${name}"`);
    o.material = material;
    // Buildings are hollow shells, so both sides of a wall have to stop the sun.
    material.shadowSide = THREE.DoubleSide;
    o.castShadow = !NO_SHADOW.has(name);
    o.receiveShadow = true;
    if (DETAIL.has(name) || (!quality.effects && name === 'solid')) o.layers.set(DETAIL_LAYER);
    const limit = VISIBLE_TO[name];
    if (limit === undefined) return;
    const geometry = o.geometry as THREE.BufferGeometry;
    geometry.computeBoundingSphere();
    fading.push({ mesh: o, sphere: geometry.boundingSphere!.clone().applyMatrix4(o.matrixWorld), limit: limit * quality.detailRange });
  };
  const pieces = ({ scene }: { scene: THREE.Group }) => {
    scene.updateMatrixWorld(true);
    const meshes: THREE.Mesh[] = [];
    scene.traverse((o: THREE.Object3D) => {
      if (o instanceof THREE.Mesh) meshes.push(o);
    });
    return meshes;
  };
  const place = (mesh: THREE.Mesh) => {
    // The root is never moved, so each mesh can keep the position it was loaded with.
    mesh.matrix.copy(mesh.matrixWorld);
    mesh.matrixAutoUpdate = false;
    prepare(mesh);
    root.add(mesh);
  };
  for (const mesh of [...pieces(town), ...pieces(backdrop)]) place(mesh);
  return {
    root,
    async loadRest() {
      for (const section of LATER) {
        const meshes = pieces(await assets.model(`street-${section}.glb`));
        // A few at a time, so that sending them to the graphics card doesn't hold up the drive.
        while (meshes.length) {
          for (const mesh of meshes.splice(0, 3)) place(mesh);
          await new Promise((resolve) => requestAnimationFrame(resolve));
        }
      }
    },
    update(camera) {
      for (const { mesh, sphere, limit } of fading) mesh.visible = sphere.center.distanceTo(camera) - sphere.radius < limit;
    },
  };
}

/** Too small to matter in reflections or shadows. */
const DETAIL = new Set(['inside', 'lamp', 'sign', 'marking', 'decal', 'shopglass', 'lantern', 'under']);
const NO_SHADOW = new Set(['shopglass', 'lamp', 'sign', 'marking', 'decal', 'under', 'field', 'asphalt', 'setts', 'grass', 'asphalt_old', 'water']);
