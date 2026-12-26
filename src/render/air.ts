import type * as THREE from 'three/webgpu';
import { cameraPosition, fog, mix, positionView, positionWorld, uniform, vec3 } from 'three/tsl';

/** Which way the sun is, as src/render/sky.ts places it. */
export const SUNWARD = vec3(0.412, 0.742, 0.528);

/** From 0 looking away from the sun to 1 looking straight at it, for each pixel. */
export const towardsSun = positionWorld.sub(cameraPosition).normalize().dot(SUNWARD).max(0);

/** Tunable as `game.air`. `thickness` is the share of light lost over each metre. */
export const AIR = { thickness: uniform(0.00011) };

/**
 * Haze on a clear June morning, thickening evenly with distance, so that hills turn paler and bluer one behind another. It
 * scatters blue light all round, and much more, nearly white, in the direction of the sun.
 */
export const air: THREE.Node = fog(
  mix(vec3(0.44, 0.60, 0.88), vec3(1.15, 1.13, 1.08), towardsSun.pow(3)),
  positionView.length().mul(AIR.thickness).negate().exp().oneMinus(),
);
