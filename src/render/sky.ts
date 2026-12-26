import * as THREE from 'three/webgpu';
import { atan, float, mix, positionWorldDirection, texture, vec2, vec3 } from 'three/tsl';
import type { Assets } from '../assets';

interface SkyMeta {
  scale: number;
  gamma: number;
  sunElevation: number;
  sunU: number;
  sunIrradiance: [number, number, number];
}

/** Compass bearing of the sun, in radians clockwise from north: mid-morning, lighting the north side of the High Street. */
const SUN_BEARING = (142 * Math.PI) / 180;
/** The panorama's own sun is clipped by the camera that shot it, so bring it back up to a clear day's ratio to the sky. */
const SUN_BOOST = 1.45;

/** The sky's saturation and brightness, set against photos of the area on clear days. */
const DEPTH = 1.22;
const BRIGHTNESS = 0.72;

export interface Sky {
  /** Keep it centred on the camera, or its far side goes out of sight a couple of kilometres from the middle of the map. */
  readonly dome: THREE.Mesh;
  readonly sunDirection: THREE.Vector3;
  readonly sunColour: THREE.Color;
}

export async function loadSky(assets: Assets): Promise<Sky> {
  const meta = await assets.json<SkyMeta>('sky.json');
  const map = await assets.texture('sky', false);
  map.wrapS = THREE.RepeatWrapping;
  map.generateMipmaps = false;
  map.minFilter = THREE.LinearFilter;

  const material = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false });
  const direction = positionWorldDirection;
  const u = atan(direction.x, direction.z.negate()).div(2 * Math.PI).add(meta.sunU - SUN_BEARING / (2 * Math.PI));
  // The image runs from straight up to the horizon.
  const v = direction.y.clamp(-1, 1).acos().div(Math.PI / 2).oneMinus();
  const encoded = texture(map, vec2(u, v.max(0.003))).level(float(0)).rgb;
  const light = encoded.pow(meta.gamma).mul(meta.scale);
  material.colorNode = mix(vec3(light.dot(vec3(0.2126, 0.7152, 0.0722))), light, DEPTH).max(0).mul(BRIGHTNESS);
  const dome = new THREE.Mesh(new THREE.SphereGeometry(4000, 48, 24), material);
  dome.frustumCulled = false;
  dome.renderOrder = -1;

  const flat = Math.cos(meta.sunElevation);
  return {
    dome,
    sunDirection: new THREE.Vector3(Math.sin(SUN_BEARING) * flat, Math.sin(meta.sunElevation), -Math.cos(SUN_BEARING) * flat),
    sunColour: new THREE.Color(...meta.sunIrradiance).multiplyScalar(SUN_BOOST),
  };
}
