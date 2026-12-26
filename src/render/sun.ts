import * as THREE from 'three/webgpu';
import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import { SHADOW_LAYER } from './layers';
import { penumbra } from './penumbra';
import type { Quality } from '../quality';
import type { Sky } from './sky';

/** Sunlight with shadows that are sharp near the camera and coarser further away. */
/** A little above what the bake assumes, for the hard contrast of a clear summer morning. */
const SUN_STRENGTH = 1.15;

export interface Sun {
  readonly light: THREE.DirectionalLight;
  update(): void;
  /** Run something that renders the scene for another camera, without redrawing the shadows for it. */
  withShadowsHeld(render: () => void): void;
}

export function createSun(scene: THREE.Scene, sky: Sky, quality: Quality, camera: THREE.PerspectiveCamera): Sun {
  const light = new THREE.DirectionalLight(sky.sunColour, SUN_STRENGTH);
  light.castShadow = true;
  light.shadow.mapSize.set(quality.shadowSize, quality.shadowSize);
  light.shadow.camera.near = 1;
  light.shadow.camera.far = 400;
  light.shadow.bias = -0.0004;
  light.shadow.normalBias = 0.025;
  light.shadow.radius = 2;
  if (quality.softShadows) light.shadow.filterNode = penumbra as unknown as typeof light.shadow.filterNode;
  light.shadow.camera.layers.enable(SHADOW_LAYER);
  scene.add(light, light.target);

  // Three.js keeps the first shadow node it sees for as long as the light lives, so this one has to last too.
  const cascades = new CSMShadowNode(light, { cascades: quality.shadowCascades, maxFar: quality.shadowDistance, mode: 'practical', lightMargin: 60 });
  cascades.fade = true;
  light.shadow.shadowNode = cascades;
  const lens = { aspect: 0, fov: 0 };
  return {
    light,
    withShadowsHeld(render) {
      const { lights } = cascades as unknown as { lights: { shadow: THREE.LightShadow }[] };
      for (const { shadow } of lights) shadow.autoUpdate = false;
      render();
      for (const { shadow } of lights) shadow.autoUpdate = true;
    },
    update() {
      const { position, aspect, fov } = camera;
      const ready = (cascades as unknown as { camera: THREE.Camera | null }).camera !== null;
      if (ready && (Math.abs(aspect - lens.aspect) > 0.01 || Math.abs(fov - lens.fov) > 0.5)) {
        Object.assign(lens, { aspect, fov });
        cascades.updateFrustums();
      }
      light.target.position.copy(position);
      light.position.copy(position).addScaledVector(sky.sunDirection, 150);
      light.target.updateMatrixWorld();
    },
  };
}
