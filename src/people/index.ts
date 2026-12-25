import * as THREE from 'three/webgpu';
import type { Assets } from '../assets';
import type { Box, MovingObstacle } from '../car/obstacle';
import type { Quality } from '../quality';
import type { Player } from '../traffic/simulation';
import type { Ground } from '../world/ground';
import { PeopleRenderer } from './render';
import { seeded } from './random';
import { Places } from './places';
import { Crowd } from './simulation';
import type { PeopleData, Person } from './types';

export interface People {
  readonly root: THREE.Group;
  readonly people: readonly Person[];
  readonly places: Places;
  update(dt: number, player: Player, camera: THREE.Camera, traffic?: readonly Box[]): void;
  obstaclesNear(x: number, y: number, radius?: number): readonly MovingObstacle[];
  reset(focus: { readonly x: number; readonly y: number }): void;
  stats(): { readonly drawCalls: number; readonly triangles: number; readonly nearCount: number; readonly farCount: number };
}

/** Load pedestrian meshes, VAT, and pavement data, and start the crowd simulation. */
export async function loadPeople(
  assets: Assets,
  ground: Ground,
  quality: Quality,
  surroundings: THREE.Texture,
  places: Places,
  focus: { readonly x: number; readonly y: number },
  deterministic: boolean,
): Promise<People> {
  const data = await assets.json<PeopleData>('people.json');
  const renderer = await PeopleRenderer.load(assets, data, quality, surroundings);
  const makeCrowd = (at: { readonly x: number; readonly y: number }) =>
    new Crowd(data, places, ground, { count: quality.people, range: quality.peopleRange, random: deterministic ? seeded(42) : Math.random }, at);
  let crowd = makeCrowd(focus);
  const ahead = new THREE.Vector3();

  return {
    root: renderer.root,
    places,
    get people() {
      return crowd.people;
    },
    update(dt, player, camera, traffic = []) {
      camera.getWorldDirection(ahead);
      crowd.update(dt, player, { x: camera.position.x, y: -camera.position.z, heading: Math.atan2(-ahead.z, ahead.x) }, traffic);
      renderer.update(crowd.people, camera.position);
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
