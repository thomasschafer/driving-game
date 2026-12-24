import * as THREE from 'three/webgpu';
import { atan, float, positionWorldDirection, texture, vec2 } from 'three/tsl';
import { loadTexture } from './textures';
import { fetchOk } from '../world/ground';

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

export interface Sky {
  readonly dome: THREE.Mesh;
  readonly sunDirection: THREE.Vector3;
  readonly sunColour: THREE.Color;
}

export async function loadSky(base: string, textureSize: number): Promise<Sky> {
  const meta = (await (await fetchOk(`${base}/sky.json`)).json()) as SkyMeta;
  const map = await loadTexture(`${base}/sky.webp`, textureSize);
  map.colorSpace = THREE.NoColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.generateMipmaps = false;
  map.minFilter = THREE.LinearFilter;

  const material = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false });
  const direction = positionWorldDirection;
  const u = atan(direction.x, direction.z.negate()).div(2 * Math.PI).add(meta.sunU - SUN_BEARING / (2 * Math.PI));
  const v = direction.y.clamp(-1, 1).acos().div(Math.PI).oneMinus();
  const encoded = texture(map, vec2(u, v.max(0.503))).level(float(0)).rgb;
  material.colorNode = encoded.pow(meta.gamma).mul(meta.scale);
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
