import type { Assets } from '../assets';
import type { CarSpec } from '../car/spec';
import type { Ground } from './ground';

type Line = readonly (readonly [number, number])[];

/** map.json, from tools/world/map_data.py. */
export interface MapData {
  readonly roads: readonly { readonly name?: string; readonly kind: 'main' | 'street' | 'lane'; readonly line: Line; readonly oneway?: true }[];
  readonly rail: readonly Line[];
  readonly water: readonly Line[];
  readonly green: readonly Line[];
  readonly places: readonly { readonly name: string; readonly kind: 'area' | 'landmark' | 'station' | 'school' | 'church' | 'pub'; readonly x: number; readonly y: number }[];
}

export interface Place {
  readonly x: number;
  readonly y: number;
  readonly heading: number;
}

/** A point in the middle of a road. */
export interface OnRoad extends Place {
  readonly road: MapData['roads'][number];
  /** Metres from the point that was asked about. */
  readonly away: number;
}

/** Metres between places to try when the nearest one is taken. */
const NEXT = 3;
/** From the middle of the road to the middle of the left-hand lane. */
const LANE = 1.35;
const CLEARANCE = 0.25;

/** Every road that can be driven, for finding a place on one. */
export class RoadMap {
  constructor(readonly data: MapData) {
    if (!data.roads.some((r) => r.line.length > 1)) throw new Error('The map has no roads');
  }

  static async load(assets: Assets): Promise<RoadMap> {
    return new RoadMap(await assets.json<MapData>('world/map.json'));
  }

  /** The nearest point on any road, facing whichever way along it is closer to `heading`, unless it's one-way. */
  nearest(x: number, y: number, heading?: number): OnRoad {
    let best: { away: number; x: number; y: number; along: number; road: MapData['roads'][number] } | undefined;
    for (const road of this.data.roads) {
      for (let i = 1; i < road.line.length; i++) {
        const [ax, ay] = road.line[i - 1]!;
        const [bx, by] = road.line[i]!;
        const [wx, wy] = [bx - ax, by - ay];
        const t = Math.max(0, Math.min(1, ((x - ax) * wx + (y - ay) * wy) / Math.max(wx * wx + wy * wy, 1e-9)));
        const [px, py] = [ax + t * wx, ay + t * wy];
        const away = Math.hypot(x - px, y - py);
        if (!best || away < best.away) best = { away, x: px, y: py, along: Math.atan2(wy, wx), road };
      }
    }
    const { along, road } = best!;
    const back = !road.oneway && heading !== undefined && Math.cos(heading - along) < 0;
    return { x: best!.x, y: best!.y, away: best!.away, road, heading: back ? along + Math.PI : along };
  }

  /** Somewhere on the left of the nearest road where a car fits between everything solid. */
  parkingFor(spec: CarSpec, ground: Ground, x: number, y: number, heading?: number): Place {
    const nearest = this.nearest(x, y, heading);
    for (let step = 0; step < 60; step++) {
      // To and fro along the road from the nearest point.
      const along = Math.ceil(step / 2) * (step % 2 ? 1 : -1) * NEXT;
      const at = this.nearest(nearest.x + Math.cos(nearest.heading) * along, nearest.y + Math.sin(nearest.heading) * along, nearest.heading);
      for (const side of at.road.oneway ? [0, LANE, -LANE] : [LANE, 0]) {
        const place = { x: at.x - Math.sin(at.heading) * side, y: at.y + Math.cos(at.heading) * side, heading: at.heading };
        if (fits(spec, ground, place)) return place;
      }
    }
    throw new Error(`Nowhere to put a car near ${x.toFixed(0)}, ${y.toFixed(0)}`);
  }
}

/** Whether a car's outline, as the physics has it, is clear of every wall. */
function fits(spec: CarSpec, ground: Ground, { x, y, heading }: Place): boolean {
  const radius = spec.width / 2 + CLEARANCE;
  const reach = spec.length / 2 - spec.width / 2;
  const centre = spec.cgToFront - spec.wheelbase / 2;
  return [centre + reach, centre, centre - reach].every((along) => {
    const [px, py] = [x + along * Math.cos(heading), y + along * Math.sin(heading)];
    return ground.wallsNear(px, py).every(([x1, y1, x2, y2]) => {
      const [wx, wy] = [x2 - x1, y2 - y1];
      const t = Math.max(0, Math.min(1, ((px - x1) * wx + (py - y1) * wy) / Math.max(wx * wx + wy * wy, 1e-9)));
      return Math.hypot(px - x1 - t * wx, py - y1 - t * wy) > radius;
    });
  });
}
