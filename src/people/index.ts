import type * as THREE from 'three/webgpu';
import type { Assets } from '../assets';
import type { Box, MovingObstacle } from '../car/obstacle';
import type { Quality } from '../quality';
import type { Player } from '../traffic/simulation';
import type { Ground } from '../world/ground';
import { PeopleRenderer } from './render';
import { Crowd } from './simulation';
import type { PeopleData, Person } from './types';

export interface People {
  readonly root: THREE.Group;
  readonly people: readonly Person[];
  update(dt: number, player: Player, camera: THREE.Vector3, traffic?: readonly Box[]): void;
  obstaclesNear(x: number, y: number, radius?: number): readonly MovingObstacle[];
  reset(focus: { readonly x: number; readonly y: number }): void;
  stats(): { readonly drawCalls: number; readonly triangles: number; readonly nearCount: number; readonly farCount: number };
}

/** Seeded PRNG so `?still` comparison views place pedestrians repeatably. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Load pedestrian meshes, VAT, and pavement data, and start the crowd simulation. */
export async function loadPeople(
  assets: Assets,
  ground: Ground,
  quality: Quality,
  surroundings: THREE.Texture,
  focus: { readonly x: number; readonly y: number },
  deterministic: boolean,
): Promise<People> {
  const data = await assets.json<PeopleData>('people.json');
  const renderer = await PeopleRenderer.load(assets, data, quality, surroundings);
  const makeCrowd = (at: { readonly x: number; readonly y: number }) =>
    new Crowd(data, ground, { count: quality.people, range: quality.peopleRange, random: deterministic ? mulberry32(42) : Math.random }, at);
  let crowd = makeCrowd(focus);

  return {
    root: renderer.root,
    get people() {
      return crowd.people;
    },
    update(dt, player, camera, traffic = []) {
      crowd.update(dt, player, { x: camera.x, y: -camera.z }, traffic);
      renderer.update(crowd.people, camera);
    },
    obstaclesNear(x, y, radius = 12) {
      return crowd.obstaclesNear(x, y, radius);
    },
    reset(at) {
      crowd = makeCrowd(at);
    },
    stats() {
      return renderer.stats();
    },
  };
}

export { Crowd, PERSON_RADIUS, boxSignedDistance } from './simulation';
export type { PeopleData, Person } from './types';
