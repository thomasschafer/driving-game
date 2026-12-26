import type * as THREE from 'three/webgpu';
import { float, Fn, frameId, interleavedGradientNoise, ivec2, Loop, reference, screenCoordinate, textureLoad, texture, vec2, vogelDiskSample } from 'three/tsl';

/** Half the width of the sun's disc for each metre of distance: how far a shadow's edge spreads as it falls away from what casts it. */
const SPREAD = 0.0047;
/** How far around each point to look for what's between it and the sun, in metres. */
const SEARCH = 0.22;
const SEARCHES = 5;
const TAPS = 8;
/** The narrowest that an edge gets, in pixels of the shadow map, which hides its steps. */
const NARROWEST = 1.3;

interface Inputs {
  readonly depthTexture: THREE.DepthTexture;
  readonly shadowCoord: THREE.Node<'vec3'>;
  readonly shadow: THREE.LightShadow;
}

/** Shadows from a sun with a size: crisp at a kerb, and soft where a tall tree or roof casts them. For `LightShadow.filterNode`. */
export const penumbra = Fn((inputs: Readonly<Record<string, unknown>>) => {
  const { depthTexture, shadowCoord, shadow } = inputs as unknown as Inputs;
  const read = (name: string) => reference(name, 'float', shadow) as unknown as THREE.Node<'float'>;
  const size = reference('mapSize', 'vec2', shadow) as unknown as THREE.Node<'vec2'>;
  const across = read('camera.right').sub(read('camera.left'));
  const deep = read('camera.far').sub(read('camera.near'));
  const spin = interleavedGradientNoise(screenCoordinate.xy.add(float(frameId.mod(32)).mul(5.588238))).mul(2 * Math.PI).toVar();
  const at = (i: THREE.Node<'int'>, count: number) => vogelDiskSample(i, count, spin) as THREE.Node<'vec2'>;

  const gap = float(0).toVar();
  const found = float(0).toVar();
  Loop({ start: 0, end: SEARCHES, type: 'int', condition: '<' }, ({ i }: { i: THREE.Node<'int'> }) => {
    const spot = shadowCoord.xy.add(at(i, SEARCHES).mul(SEARCH).div(across)).clamp(0, 0.9999).mul(size);
    const behind = shadowCoord.z.sub(textureLoad(depthTexture, ivec2(spot)).r);
    const blocks = behind.greaterThan(0).select(float(1), float(0));
    gap.addAssign(behind.mul(blocks));
    found.addAssign(blocks);
  });
  const reach = gap.div(found.max(1)).mul(deep).mul(SPREAD).div(across).max(float(NARROWEST).div(size.x)).toVar();
  const lit = float(0).toVar();
  Loop({ start: 0, end: TAPS, type: 'int', condition: '<' }, ({ i }: { i: THREE.Node<'int'> }) => {
    lit.addAssign(texture(depthTexture, shadowCoord.xy.add(vec2(at(i, TAPS)).mul(reach))).compare(shadowCoord.z));
  });
  return lit.div(TAPS);
});
