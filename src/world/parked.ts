import * as THREE from 'three/webgpu';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import type { CarLook, CarModels } from './cars';

export interface ParkedCar extends CarLook {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
  readonly pitch: number;
  readonly roll: number;
}

/** Metres within which cars get their detailed model. */
export const DETAILED_TO = 38;
/** And beyond which parked ones aren't drawn at all. */
const GONE_AT = 260;

export interface Parked {
  readonly root: THREE.Group;
  readonly cars: readonly ParkedCar[];
  update(camera: THREE.Vector3): void;
}

/** Cars parked along the street. */
export async function loadParked(assets: Pick<Assets, 'json'>, quality: Quality, loading: Promise<CarModels>): Promise<Parked> {
  const [models, cars] = await Promise.all([loading, assets.json<ParkedCar[]>('parked.json')]);
  const root = new THREE.Group();
  const placed = cars.map((car) => {
    const group = models.car(car, true);
    group.position.set(car.x, car.z, -car.y);
    group.rotation.set(car.roll, car.heading, car.pitch, 'YXZ');
    group.updateMatrix();
    group.visible = false;
    root.add(group);
    return { car, group, distant: false };
  });
  // They never move, so there's no need to keep working out where they are.
  root.updateMatrixWorld(true);
  root.matrixWorldAutoUpdate = false;
  return {
    root,
    cars,
    update(camera) {
      for (const place of placed) {
        const { car, group } = place;
        const distance = group.position.distanceTo(camera);
        group.visible = distance < DETAILED_TO * quality.detailRange;
        const distant = !group.visible && distance < GONE_AT;
        if (distant === place.distant) continue;
        place.distant = distant;
        if (distant) models.crowds.show(car, group.matrix);
        else models.crowds.hide(car);
      }
    },
  };
}
