import * as THREE from 'three/webgpu';
import type { Quality } from '../quality';
import { release } from '../render/release';
import type { CarLook, CarModels } from './cars';

export interface ParkedCar extends CarLook {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
  readonly pitch: number;
  readonly roll: number;
}

interface Standing {
  readonly car: ParkedCar;
  readonly group: THREE.Group;
  distant: boolean;
}

/** Metres within which cars get their detailed model. */
export const DETAILED_TO = 38;
/** And beyond which parked ones aren't drawn at all. */
const GONE_AT = 260;

/** Cars parked along the streets, on the tiles that are loaded. */
export class Parked {
  readonly root = new THREE.Group();
  private readonly tiles = new Map<string, readonly Standing[]>();

  constructor(private readonly models: CarModels, private readonly quality: Quality) {
    // They never move, so there's no need to keep working out where they are.
    this.root.matrixWorldAutoUpdate = false;
  }

  add(tile: string, cars: readonly ParkedCar[]): void {
    this.tiles.set(tile, cars.map((car) => {
      const group = this.models.car(car, true);
      group.position.set(car.x, car.z, -car.y);
      group.rotation.set(car.roll, car.heading, car.pitch, 'YXZ');
      group.updateMatrixWorld(true);
      group.visible = false;
      this.root.add(group);
      return { car, group, distant: false };
    }));
  }

  remove(tile: string): void {
    const standing = this.tiles.get(tile);
    if (!standing) throw new Error(`No parked cars are loaded for tile ${tile}`);
    for (const { car, group, distant } of standing) {
      this.root.remove(group);
      release(group);
      if (distant) this.models.crowds.hide(car);
    }
    this.tiles.delete(tile);
  }

  update(camera: THREE.Vector3): void {
    for (const standing of this.tiles.values()) {
      for (const place of standing) {
        const { car, group } = place;
        const distance = group.position.distanceTo(camera);
        group.visible = distance < DETAILED_TO * this.quality.detailRange;
        const distant = !group.visible && distance < GONE_AT * this.quality.detailRange;
        if (distant === place.distant) continue;
        place.distant = distant;
        if (distant) this.models.crowds.show(car, group.matrix);
        else this.models.crowds.hide(car);
      }
    }
  }
}
