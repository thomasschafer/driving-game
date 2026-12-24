import * as THREE from 'three/webgpu';
import { gltf } from '../render/loader';
import { streetMaterials } from './materials';

/** Load the street model and give each surface its material. */
export async function loadStreet(base: string, renderer: THREE.WebGPURenderer, surroundings: THREE.Texture): Promise<THREE.Group> {
  const [{ scene }, library] = await Promise.all([gltf.loadAsync(`${base}/street.glb`), streetMaterials(base, renderer, surroundings)]);
  scene.traverse((o: THREE.Object3D) => {
    if (!(o instanceof THREE.Mesh)) return;
    const name = (o.material as THREE.Material).name;
    const material = library[name];
    if (!material) throw new Error(`No street material called "${name}"`);
    o.material = material;
    o.castShadow = o.userData.castShadow !== false;
    o.receiveShadow = true;
    o.matrixAutoUpdate = false;
  });
  return scene;
}
