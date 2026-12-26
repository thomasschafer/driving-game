import * as THREE from 'three/webgpu';
import { float, Fn, interleavedGradientNoise, Loop, mix, mrt, normalView, output, pass, renderOutput, screenCoordinate, screenUV, textureSize, uniform, vec2, vec3, vec4, velocity } from 'three/tsl';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';

export interface Pipeline {
  render(): void;
  /** Follow the brightness of the scene, as a camera would. */
  meter(dt: number): void;
}

/** Bring back edges softened by anti-aliasing and upscaling, without ringing: never past the brightest or darkest neighbour. */
const crisp = Fn(([image]: [THREE.TextureNode]) => {
  const pixel = vec2(1).div(vec2(textureSize(image, 0)));
  const at = (x: number, y: number) => image.sample(screenUV.add(pixel.mul(vec2(x, y)))).rgb;
  const [middle, left, right, up, down] = [at(0, 0), at(-1, 0), at(1, 0), at(0, -1), at(0, 1)];
  const low = middle.min(left).min(right).min(up).min(down);
  const high = middle.max(left).max(right).max(up).max(down);
  return middle.add(middle.mul(4).sub(left).sub(right).sub(up).sub(down).mul(0.22)).clamp(low, high);
});

const BLUR_TAPS = 9;
/** Share of each frame that the shutter is open. */
const SHUTTER = 0.55;

/** Motion blur along each pixel's path, leaving out taps that move differently, so that the car stays crisp against the road. */
const shutter = Fn(([image, velocity]: [THREE.TextureNode, THREE.TextureNode]) => {
  const path = (at: THREE.Node<'vec2'>) => velocity.sample(at).xy.mul(vec2(0.5, -0.5)).mul(SHUTTER);
  const here = path(screenUV).toVar();
  const speed = here.length().toVar();
  // Very fast pixels, such as walls at the edge of the screen, would need more taps than this to blur smoothly.
  here.mulAssign(float(0.045).div(speed.max(0.045)));
  const sum = vec4(image.sample(screenUV).rgb, 1).toVar();
  Loop({ start: 0, end: BLUR_TAPS, type: 'int', condition: '<' }, ({ i }: { i: THREE.Node<'int'> }) => {
    const at = screenUV.add(here.mul(i.toFloat().add(0.5).add(interleavedGradientNoise(screenCoordinate.xy).sub(0.5)).div(BLUR_TAPS).sub(0.5)));
    const alike = path(at).length().div(speed.max(0.0005)).smoothstep(0.35, 0.75).max(speed.lessThan(0.0008).select(1, 0));
    sum.addAssign(vec4(image.sample(at).rgb.mul(alike), alike));
  });
  return sum.rgb.div(sum.a);
});

/** Uniforms, so that they can be tuned while the game runs (`game.look`). */
export const LOOK = { saturation: uniform(0.98), exposure: uniform(0.9), fill: uniform(0.45) };

/** How steep the middle of the film's curve is, how hard its shoulder is, the brightest light it can tell from white, and what mid-grey prints as. */
const FILM = { contrast: 1.42, shoulder: 0.97, white: 9, middle: 0.18, print: 0.185 };
/** How bright a shadow can be, on the way to the tone curve, before it's no longer lifted. */
const SHADOW = 0.07;
/** Channels mix a little on film and sensors alike, so bright colours pale towards white instead of turning neon. */
const CROSSTALK = 0.05;

/** Tone mapping by the kind of curve that cameras use for their own prints, on each channel, which deepens colours as it adds contrast. */
const develop = (() => {
  const { contrast: a, shoulder: d, white, middle, print } = FILM;
  const [m, w, md, wd] = [middle ** a, white ** a, middle ** (a * d), white ** (a * d)];
  const b = (w * print - m) / ((wd - md) * print);
  const c = (wd * m - w * md * print) / ((wd - md) * print);
  return Fn(([seen]: [THREE.Node<'vec3'>]) => {
    // Cameras lift the shadows of a sunny picture, or half of it would be black.
    const lift = seen.dot(vec3(0.2126, 0.7152, 0.0722)).div(-SHADOW).exp().mul(LOOK.fill).add(1);
    const light = seen.mul(lift).toVar();
    const grey = light.dot(vec3(0.2126, 0.7152, 0.0722));
    const mixed = mix(mix(light, vec3(grey), CROSSTALK), vec3(grey), LOOK.saturation.oneMinus()).max(1e-5);
    return mixed.pow(a).div(mixed.pow(a * d).mul(b).add(c)).clamp(0, 1);
  });
})();

const EXPOSURE = 1.75;
/** `typical` is the brightness of the shaded High Street, which EXPOSURE suits. Strength 1 would even everything out. */
const METER = { width: 32, height: 18, typical: 0.2, strength: 0.6 };

/** Geometric mean brightness of the lower two thirds of the picture, where the street is. */
function brightness(pixels: Uint16Array): number {
  const stride = pixels.length / METER.height;
  let sum = 0;
  let count = 0;
  for (let y = Math.floor(METER.height / 3); y < METER.height; y++) {
    for (let x = 0; x < METER.width; x++) {
      const at = (c: number) => THREE.DataUtils.fromHalfFloat(pixels[y * stride + x * 4 + c]!);
      sum += Math.log(Math.max(at(0) * 0.2126 + at(1) * 0.7152 + at(2) * 0.0722, 1e-3));
      count++;
    }
  }
  return Math.exp(sum / count);
}

/**
 * Scene, then temporal anti-aliasing, vignette and filmic tone mapping. `effects` adds ambient occlusion and a little lens
 * bloom.
 */
export function createPipeline(renderer: THREE.WebGPURenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera, effects: boolean): Pipeline {
  const pipeline = new THREE.RenderPipeline(renderer);
  pipeline.outputColorTransform = false;

  const scenePass = pass(scene, camera, { samples: 0 });
  scenePass.setMRT(mrt(effects ? { output, normal: normalView, velocity } : { output, velocity }));
  const colour = scenePass.getTextureNode('output');
  const depth = scenePass.getTextureNode('depth');

  const occluded = () => {
    const occlusion = ao(depth, scenePass.getTextureNode('normal'), camera);
    occlusion.resolutionScale = 0.5;
    occlusion.radius.value = 0.45;
    occlusion.thickness.value = 0.6;
    const shade = occlusion.getTextureNode().sample(screenUV).r;
    return vec4(colour.rgb.mul(shade.mul(0.85).add(0.15)), colour.a);
  };
  const lit = effects ? occluded() : colour;

  const steady = traa(lit, depth, scenePass.getTextureNode('velocity'), camera);
  // The check for newly uncovered pixels assumes only the camera moves, so it would throw away the player's car every frame.
  steady.depthThreshold = 1;
  const history = (steady as unknown as { getTextureNode(): THREE.TextureNode }).getTextureNode();
  const moving = effects ? shutter(history, scenePass.getTextureNode('velocity')) : crisp(history);
  const image = effects ? moving.add(bloom(steady.min(10), 0.09, 0.15, 1.6).rgb) : moving;

  const exposure = uniform(EXPOSURE);
  const corner = screenUV.sub(0.5).length();
  const vignette = float(1).sub(corner.pow(2.4).mul(0.42));
  const print = develop(image.mul(exposure).mul(LOOK.exposure).mul(vignette));
  pipeline.outputNode = renderOutput(vec4(print, 1), THREE.NoToneMapping, THREE.SRGBColorSpace);
  // A tiny copy of the picture, read back now and then to judge how bright it is.
  const target = new THREE.RenderTarget(METER.width, METER.height, { type: THREE.HalfFloatType, depthBuffer: false });
  const sampler = new THREE.NodeMaterial();
  sampler.fragmentNode = vec4(steady.rgb.min(40), 1);
  const quad = new THREE.QuadMesh(sampler);
  let wanted = EXPOSURE;
  let due = 0;
  let reading = false;
  return {
    render: () => pipeline.render(),
    meter(dt) {
      exposure.value += (wanted - exposure.value) * (1 - Math.exp(-dt * 1.4));
      due -= dt;
      if (due > 0 || reading) return;
      due = 0.25;
      reading = true;
      const previous = renderer.getRenderTarget();
      renderer.setRenderTarget(target);
      quad.render(renderer);
      renderer.setRenderTarget(previous);
      renderer.readRenderTargetPixelsAsync(target, 0, 0, METER.width, METER.height).then((pixels) => {
        const level = brightness(pixels as Uint16Array);
        // One broken pixel would otherwise black out the picture for good.
        if (Number.isFinite(level) && level > 0) wanted = Math.min(Math.max(EXPOSURE * (METER.typical / level) ** METER.strength, EXPOSURE * 0.5), EXPOSURE * 1.3);
      }).catch((error: unknown) => console.warn('Could not read the light meter:', error)).finally(() => (reading = false));
    },
  };
}
