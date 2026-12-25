import * as THREE from 'three/webgpu';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import { DETAIL_LAYER } from '../render/layers';
import { release } from '../render/release';
import { type TileAt, tileName } from './ground';
import { streetMaterials } from './materials';

/** Metres beyond which small things aren't worth drawing. */
const VISIBLE_TO: Record<string, number> = { asphalt_old: 420, grass: 520, under: 60, glass: 340, inside: 75, lamp: 90, sign: 130, marking: 160, cutout: 130, decal: 90, solid: 260, shopglass: 220 };
/** Too small to matter in reflections or shadows. */
const DETAIL = new Set(['inside', 'lamp', 'sign', 'marking', 'decal', 'shopglass', 'lantern', 'under']);
const NO_SHADOW = new Set(['shopglass', 'lamp', 'sign', 'marking', 'decal', 'under', 'field', 'asphalt', 'setts', 'grass', 'asphalt_old', 'water']);
/** Meshes put in place in each frame, so that sending them to the graphics card doesn't hold up the drive. */
const PER_FRAME = 3;

interface Piece {
  readonly mesh: THREE.Mesh;
  readonly sphere: THREE.Sphere;
  readonly limit: number;
}

/** The streets themselves: in full on the tiles that are loaded, and coarsely everywhere else. */
export class Street {
  readonly root = new THREE.Group();
  private readonly tiles = new Map<string, readonly Piece[]>();

  private constructor(private readonly assets: Assets, private readonly quality: Quality, private readonly library: Record<string, THREE.Material>, private readonly far: ReadonlyMap<string, THREE.Object3D>) {
    // Nothing here is ever moved, so each mesh can keep the position it was loaded with.
    this.root.matrixWorldAutoUpdate = false;
    // Buildings are hollow shells, so both sides of a wall have to stop the sun.
    for (const material of Object.values(library)) material.shadowSide = THREE.DoubleSide;
  }

  static async load(assets: Assets, quality: Quality, surroundings: THREE.Texture): Promise<Street> {
    const [distance, library] = await Promise.all([assets.model('world/far.glb'), streetMaterials(assets, quality, surroundings)]);
    distance.scene.updateMatrixWorld(true);
    const far = new Map(distance.scene.children.map((node) => [node.name, node]));
    const street = new Street(assets, quality, library, far);
    for (const node of far.values()) {
      for (const mesh of meshesIn(node)) mesh.material = street.material(mesh);
      node.updateMatrixWorld(true);
    }
    street.root.add(...far.values());
    return street;
  }

  /** Bring in a tile's streets, a few meshes at a time, and then drop the coarse version of it. */
  async add(at: TileAt): Promise<void> {
    const name = tileName(at);
    const { scene } = await this.assets.model(`world/${name}.glb`);
    scene.updateMatrixWorld(true);
    const pieces: Piece[] = [];
    const meshes = meshesIn(scene);
    while (meshes.length) {
      for (const mesh of meshes.splice(0, PER_FRAME)) {
        mesh.matrix.copy(mesh.matrixWorld);
        mesh.matrixAutoUpdate = false;
        pieces.push(this.prepare(mesh));
        this.root.add(mesh);
      }
      await new Promise((resolve) => requestAnimationFrame(resolve));
    }
    this.tiles.set(name, pieces);
    this.showFar(name, false);
  }

  remove(at: TileAt): void {
    const name = tileName(at);
    const pieces = this.tiles.get(name);
    if (!pieces) throw new Error(`The streets of tile ${name} aren't loaded`);
    this.showFar(name, true);
    for (const { mesh } of pieces) {
      this.root.remove(mesh);
      release(mesh);
      mesh.geometry.dispose();
    }
    this.tiles.delete(name);
  }

  /** Hide details too far from the camera to see. */
  update(camera: THREE.Vector3): void {
    for (const pieces of this.tiles.values()) for (const { mesh, sphere, limit } of pieces) mesh.visible = sphere.center.distanceTo(camera) - sphere.radius < limit;
  }

  private showFar(name: string, shown: boolean): void {
    const node = this.far.get(name);
    if (!node) throw new Error(`far.glb has no "${name}"`);
    node.visible = shown;
  }

  private material(mesh: THREE.Mesh): THREE.Material {
    const { name } = mesh.material as THREE.Material;
    const found = this.library[name];
    if (!found) throw new Error(`No street material called "${name}"`);
    return found;
  }

  private prepare(mesh: THREE.Mesh): Piece {
    const { name } = mesh.material as THREE.Material;
    mesh.material = this.material(mesh);
    mesh.castShadow = !NO_SHADOW.has(name);
    mesh.receiveShadow = true;
    if (DETAIL.has(name) || (!this.quality.effects && name === 'solid')) mesh.layers.set(DETAIL_LAYER);
    const geometry = mesh.geometry as THREE.BufferGeometry;
    geometry.computeBoundingSphere();
    return { mesh, sphere: geometry.boundingSphere!.clone().applyMatrix4(mesh.matrixWorld), limit: (VISIBLE_TO[name] ?? Infinity) * this.quality.detailRange };
  }
}

function meshesIn(root: THREE.Object3D): THREE.Mesh[] {
  const meshes: THREE.Mesh[] = [];
  root.traverse((o) => {
    if (o instanceof THREE.Mesh) meshes.push(o);
  });
  return meshes;
}
