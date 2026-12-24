import * as THREE from 'three/webgpu';
import { normalViewGeometry, positionViewDirection } from 'three/tsl';

/**
 * For leaves on flat cards, whose normals follow the plant as a whole: never turned far from the camera, because a surface
 * seen edge-on reflects the sky like a mirror.
 */
export const leafNormal = normalViewGeometry.add(positionViewDirection.mul(normalViewGeometry.dot(positionViewDirection).oneMinus().mul(0.55))).normalize();

/** Compressed models keep a scale on their node; bake it in, so that instances and shaders see real sizes. */
export function dequantised(source: THREE.BufferGeometry, transform: THREE.Matrix4): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setIndex(source.index);
  if (!source.getAttribute('position')) throw new Error('Model has no positions');
  for (const name of ['position', 'normal', 'uv', 'color']) {
    const from = source.getAttribute(name);
    if (!from) continue;
    const values = new Float32Array(from.count * from.itemSize);
    for (let i = 0; i < from.count; i++) for (let c = 0; c < from.itemSize; c++) values[i * from.itemSize + c] = from.getComponent(i, c);
    geometry.setAttribute(name, new THREE.BufferAttribute(values, from.itemSize));
  }
  geometry.applyMatrix4(transform);
  return geometry;
}
