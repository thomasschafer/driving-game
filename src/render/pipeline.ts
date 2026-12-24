import * as THREE from 'three/webgpu';
import { float, metalness, mrt, normalView, output, pass, renderOutput, roughness, screenUV, uniform, vec2, vec4, velocity } from 'three/tsl';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';

export interface Pipeline {
  render(): void;
  readonly exposure: { value: number };
}

/** Scene, then ambient occlusion, temporal anti-aliasing, a little lens bloom and vignette, then filmic tone mapping. */
export function createPipeline(renderer: THREE.WebGPURenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera): Pipeline {
  const pipeline = new THREE.RenderPipeline(renderer);
  pipeline.outputColorTransform = false;

  const scenePass = pass(scene, camera, { samples: 0 });
  scenePass.setMRT(mrt({ output, normal: normalView, velocity, surface: vec2(metalness, roughness) }));
  const colour = scenePass.getTextureNode('output');
  const depth = scenePass.getTextureNode('depth');
  const normal = scenePass.getTextureNode('normal');

  const occlusion = ao(depth, normal, camera);
  occlusion.resolutionScale = 0.5;
  occlusion.radius.value = 0.45;
  occlusion.thickness.value = 0.6;
  const shade = occlusion.getTextureNode().sample(screenUV).r;
  const lit = vec4(colour.rgb.mul(shade.mul(0.85).add(0.15)), colour.a);

  const steady = traa(lit, depth, scenePass.getTextureNode('velocity'), camera);
  const glow = bloom(steady, 0.12, 0.5, 1.6);

  const exposure = uniform(1.75);
  const corner = screenUV.sub(0.5).length();
  const vignette = float(1).sub(corner.pow(2.4).mul(0.42));
  pipeline.outputNode = renderOutput(vec4(steady.rgb.add(glow.rgb).mul(exposure).mul(vignette), 1), THREE.AgXToneMapping, THREE.SRGBColorSpace);
  return { render: () => pipeline.render(), exposure };
}
