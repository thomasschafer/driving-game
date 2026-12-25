import type { Assets } from '../assets';
import { describe, report } from '../report';
import type { Places } from '../people/places';
import type { Quality } from '../quality';
import { Ground, type TileFacts, tileName, type WorldMeta } from './ground';
import type { Parked } from './parked';
import { Streamer } from './streamer';
import type { Street } from './street';

/** Metres from the car within which the ground and everything on it but the streets themselves are loaded. */
const GROUND_WITHIN = 420;
/** What has to be there before a car can be put down, and before one can carry on driving. */
const TO_START = { ground: 200, street: 90 };
const TO_DRIVE = { ground: 40, street: 15 };

/** Keeps the tiles around the car loaded. */
export class World {
  private readonly streamer: Streamer;

  constructor(assets: Assets, readonly ground: Ground, street: Street, parked: Parked, places: Places, quality: Quality) {
    this.streamer = new Streamer(ground.meta, [
      {
        name: 'ground', within: Math.max(GROUND_WITHIN, quality.streetRange),
        async load(at) {
          const name = tileName(at);
          const [facts, bytes] = await Promise.all([assets.json<TileFacts>(`world/${name}.json`), assets.bytes(`world/${name}.bin`)]);
          ground.add(at, facts, bytes);
          parked.add(name, facts.parked);
          places.add(name, facts.people);
        },
        unload(at) {
          const name = tileName(at);
          ground.remove(at);
          parked.remove(name);
          places.remove(name);
        },
      },
      { name: 'street', within: quality.streetRange, after: 'ground', load: (at) => street.add(at), unload: (at) => street.remove(at) },
    ], (error) => {
      console.error('A tile failed to load, and will be tried again:', error);
      report(`a tile failed: ${describe(error)}`);
    });
  }

  static async meta(assets: Assets): Promise<Ground> {
    return new Ground(await assets.json<WorldMeta>('world/world.json'));
  }

  update(x: number, y: number): void {
    this.streamer.update(x, y);
  }

  /** Whether there's enough here to drive on. */
  drivable(x: number, y: number): boolean {
    return this.enough(x, y, TO_DRIVE);
  }

  /** Load what a car needs around a point, wherever the last one was. */
  async arrive(x: number, y: number): Promise<void> {
    this.update(x, y);
    while (!this.enough(x, y, TO_START)) await new Promise((resolve) => setTimeout(resolve, 50));
  }

  /** Resolves once everything that belongs around a point is there. */
  async complete(x: number, y: number, quality: Quality): Promise<void> {
    while (!this.enough(x, y, { ground: GROUND_WITHIN, street: quality.streetRange })) await new Promise((resolve) => setTimeout(resolve, 100));
  }

  private enough(x: number, y: number, within: typeof TO_START): boolean {
    return this.streamer.ready('ground', x, y, within.ground) && this.streamer.ready('street', x, y, within.street);
  }
}
