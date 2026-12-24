import * as THREE from 'three/webgpu';
import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import type { Sky } from './sky';

/** Sunlight with shadows that are sharp near the camera and coarser further away. */
export function createSun(scene: THREE.Scene, sky: Sky, camera: () => THREE.PerspectiveCamera): { update(): void; rebuild(): void } {
  const light = new THREE.DirectionalLight(sky.sunColour, 1);
  light.castShadow = true;
  light.shadow.mapSize.set(2048, 2048);
  light.shadow.camera.near = 1;
  light.shadow.camera.far = 400;
  light.shadow.bias = -0.0004;
  light.shadow.normalBias = 0.025;
  light.shadow.radius = 2;
  scene.add(light, light.target);

  const build = () => {
    const cascades = new CSMShadowNode(light, { cascades: 3, maxFar: 170, mode: 'practical', lightMargin: 60 });
    cascades.fade = true;
    light.shadow.shadowNode = cascades;
  };
  build();
  return {
    rebuild: build,
    update() {
      const { position } = camera();
      light.target.position.copy(position);
      light.position.copy(position).addScaledVector(sky.sunDirection, 150);
      light.target.updateMatrixWorld();
    },
  };
}
