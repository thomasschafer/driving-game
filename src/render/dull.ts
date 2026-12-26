import type * as THREE from 'three/webgpu';
import { specularColor, specularColorBlended, specularF90, vec3 } from 'three/tsl';

/**
 * How much a surface shines towards a low sun or sky, as a share of what a smooth one would. Rough ones are full of
 * their own shadows, and without this all of them would turn white against the sun.
 */
export function dull<M extends THREE.MeshStandardNodeMaterial>(material: M, glare: THREE.Node<'float'>): M {
  material.setupSpecular = () => {
    const straight = vec3(glare.mul(2).min(1).mul(0.04));
    specularColor.assign(straight);
    specularColorBlended.assign(straight);
    specularF90.assign(glare);
  };
  return material;
}
