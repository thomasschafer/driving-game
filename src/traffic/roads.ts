import type { Assets } from '../assets';

/** traffic.json, written by tools/world/traffic_data.py. */
export interface RoadData {
  readonly paths: readonly {
    readonly kind: string;
    readonly turn: string;
    /** The paths that can follow this one. */
    readonly then: readonly number[];
    /** How busy it is, for choosing between them. */
    readonly weight: number;
    readonly town: boolean;
    readonly length: number;
    readonly control: readonly (readonly [number, number])[];
    readonly speed: readonly number[];
    /** Evenly spaced heights, for paths that leave the area that Ground covers. */
    readonly z?: readonly number[];
  }[];
  readonly zones: readonly (readonly [number, number, number, number, number, number, string])[];
  readonly posts: readonly (readonly [number, number])[];
  readonly seen: string;
}

const KINDS = ['road', 'turn'] as const;
const TURNS = ['left', 'right', 'ahead'] as const;
/** Which of a zone's two sides gives way. Where paths "split" there's nothing to give way to, only a car in front to follow. */
const RULES = ['first', 'second', 'either', 'split'] as const;
export type Turn = (typeof TURNS)[number];
export type Rule = (typeof RULES)[number];
export type Side = 0 | 1;

/** A stretch of road that cars on two different paths can't share. */
export interface Zone {
  readonly id: number;
  readonly rule: Rule;
  readonly sides: readonly [Crossing, Crossing];
}

/** One path's side of a zone: a car is in the way while its rear axle is between these distances along it. */
export interface Crossing {
  readonly zone: number;
  readonly side: Side;
  readonly path: number;
  readonly start: number;
  readonly end: number;
}

export interface Point {
  x: number;
  y: number;
  /** Direction of travel, anticlockwise from east. */
  angle: number;
  /** Curvature, positive to the left, 1/m. */
  bend: number;
}

const STEP = 0.25;

/** What the middle of a car's rear axle follows. */
export class Path {
  /** Paths that lead into this one. */
  readonly from: number[] = [];
  readonly crossings: Crossing[] = [];
  /** The path at the edge of the map that this one can only lead to, if that's so. */
  leadsOff: number | undefined;
  readonly length: number;
  private readonly xs: Float64Array;
  private readonly ys: Float64Array;
  private readonly angles: Float64Array;
  private readonly bends: Float64Array;
  private readonly speeds: Float64Array;

  constructor(readonly id: number, readonly kind: (typeof KINDS)[number], readonly turn: Turn, readonly then: readonly number[], readonly weight: number, readonly town: boolean, control: RoadData['paths'][number]['control'], speed: readonly number[], private readonly levels: readonly number[] | undefined) {
    const PER = 16;
    const count = (control.length - 3) * PER + 1;
    const [px, py, pa, pb, ps] = [0, 1, 2, 3, 4].map(() => new Float64Array(count)) as [Float64Array, Float64Array, Float64Array, Float64Array, Float64Array];
    for (let k = 0; k < count; k++) {
      const span = Math.min(Math.floor(k / PER), control.length - 4);
      const u = k / PER - span;
      const w = [(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3];
      const d = [-((1 - u) ** 2), 3 * u ** 2 - 4 * u, -3 * u ** 2 + 2 * u + 1, u ** 2];
      const c = [1 - u, 3 * u - 2, -3 * u + 1, u];
      const [at, by, on] = [[0, 0], [0, 0], [0, 0]] as [number[], number[], number[]];
      for (let i = 0; i < 4; i++) {
        for (let axis = 0; axis < 2; axis++) {
          const p = control[span + i]![axis]!;
          at[axis]! += (p * w[i]!) / 6;
          by[axis]! += (p * d[i]!) / 2;
          on[axis]! += p * c[i]!;
        }
      }
      px[k] = at[0]!;
      py[k] = at[1]!;
      const angle = Math.atan2(by[1]!, by[0]!);
      pa[k] = k ? pa[k - 1]! + wrap(angle - pa[k - 1]!) : angle;
      pb[k] = (by[0]! * on[1]! - by[1]! * on[0]!) / Math.hypot(by[0]!, by[1]!) ** 3;
      ps[k] = k ? ps[k - 1]! + Math.hypot(px[k]! - px[k - 1]!, py[k]! - py[k - 1]!) : 0;
    }
    this.length = ps[count - 1]!;
    const steps = Math.ceil(this.length / STEP) + 1;
    [this.xs, this.ys, this.angles, this.bends, this.speeds] = [0, 1, 2, 3, 4].map(() => new Float64Array(steps)) as [Float64Array, Float64Array, Float64Array, Float64Array, Float64Array];
    for (let i = 0, k = 0; i < steps; i++) {
      const s = Math.min(i * STEP, this.length);
      while (k < count - 2 && ps[k + 1]! < s) k++;
      const t = (s - ps[k]!) / Math.max(ps[k + 1]! - ps[k]!, 1e-9);
      const mix = (from: Float64Array) => from[k]! + (from[k + 1]! - from[k]!) * t;
      this.xs[i] = mix(px);
      this.ys[i] = mix(py);
      this.angles[i] = mix(pa);
      this.bends[i] = mix(pb);
      const place = (s / this.length) * (speed.length - 1);
      const low = Math.min(Math.floor(place), speed.length - 2);
      this.speeds[i] = speed[low]! + (speed[low + 1]! - speed[low]!) * (place - low);
    }
  }

  /** Fills in where the path is, `s` metres along. */
  at(s: number, out: Point): Point {
    const place = Math.max(0, Math.min(s, this.length)) / STEP;
    const i = Math.min(Math.floor(place), this.xs.length - 2);
    // The last step is shorter than the rest.
    const t = i === this.xs.length - 2 ? (place - i) * STEP / Math.max(this.length - i * STEP, 1e-9) : place - i;
    out.x = this.xs[i]! + (this.xs[i + 1]! - this.xs[i]!) * t;
    out.y = this.ys[i]! + (this.ys[i + 1]! - this.ys[i]!) * t;
    out.angle = this.angles[i]! + (this.angles[i + 1]! - this.angles[i]!) * t;
    out.bend = this.bends[i]! + (this.bends[i + 1]! - this.bends[i]!) * t;
    return out;
  }

  /** Height above sea level, where Ground doesn't know it. */
  height(s: number): number | undefined {
    if (!this.levels) return undefined;
    const place = (Math.max(0, Math.min(s / this.length, 1))) * (this.levels.length - 1);
    const i = Math.min(Math.floor(place), this.levels.length - 2);
    return this.levels[i]! + (this.levels[i + 1]! - this.levels[i]!) * (place - i);
  }

  /** A comfortable speed there, m/s. */
  speed(s: number): number {
    return this.speeds[Math.max(0, Math.min(this.speeds.length - 1, Math.round(s / STEP)))]!;
  }
}

/** Somewhere along a path. */
export interface Spot {
  readonly path: number;
  readonly s: number;
  /** Which post it's nearest, for telling whether the player can see it. */
  readonly post: number;
}

const CELL = 8;
const SPOT_EVERY = 2;

/** The lanes that traffic drives along, where they get in each other's way, and what can be seen from where. */
export class Roads {
  readonly paths: readonly Path[];
  readonly zones: readonly Zone[];
  /** Every couple of metres along every path. */
  readonly spots: readonly Spot[];
  private readonly cells = new Map<number, Spot[]>();
  private readonly posts: RoadData['posts'];
  private readonly sight: Uint8Array;
  private readonly stride: number;
  private readonly firstSpot: number[] = [];

  constructor(data: RoadData) {
    const count = data.paths.length;
    this.paths = data.paths.map((p, i) => {
      if (p.control.length < 4 || p.speed.length < 2 || p.then.some((t) => !(t in data.paths))) throw new Error(`Traffic path ${i} is broken`);
      const path = new Path(i, oneOf(KINDS, p.kind), oneOf(TURNS, p.turn), p.then, p.weight, p.town, p.control, p.speed, p.z);
      if (Math.abs(path.length - p.length) > 0.05) throw new Error(`Traffic path ${i} should be ${p.length} m long but is ${path.length.toFixed(2)} m`);
      return path;
    });
    for (const path of this.paths) for (const next of path.then) this.paths[next]!.from.push(path.id);
    for (let changed = true; changed; ) {
      changed = false;
      for (const path of this.paths) {
        if (path.leadsOff !== undefined) continue;
        const ends = path.then.map((id) => this.paths[id]!.leadsOff);
        if (ends.some((end) => end === undefined)) continue;
        path.leadsOff = ends[0] ?? path.id;
        changed = true;
      }
    }
    this.zones = data.zones.map(([a, a0, a1, b, b0, b1, rule], id) => {
      if (a >= count || b >= count) throw new Error(`Traffic zone ${id} is on a path that doesn't exist`);
      const side = (which: Side, path: number, start: number, end: number): Crossing => {
        // Rounding must not leave a gap at the end of a path.
        const crossing = { zone: id, side: which, path, start, end: end > this.paths[path]!.length - 0.6 ? Infinity : end };
        this.paths[path]!.crossings.push(crossing);
        return crossing;
      };
      return { id, rule: oneOf(RULES, rule), sides: [side(0, a, a0, a1), side(1, b, b0, b1)] };
    });
    for (const path of this.paths) path.crossings.sort((p, q) => p.start - q.start);

    this.posts = data.posts;
    this.stride = Math.ceil(data.posts.length / 8);
    this.sight = Uint8Array.from(atob(data.seen), (c) => c.charCodeAt(0));
    if (this.sight.length !== this.stride * data.posts.length) throw new Error(`Traffic sight lines have ${this.sight.length} bytes, expected ${this.stride * data.posts.length}`);

    const spots: Spot[] = [];
    const point: Point = { x: 0, y: 0, angle: 0, bend: 0 };
    for (const path of this.paths) {
      this.firstSpot.push(spots.length);
      for (let s = 0; s <= path.length; s += SPOT_EVERY) {
        path.at(s, point);
        const spot = { path: path.id, s, post: this.nearestPost(point.x, point.y).index };
        spots.push(spot);
        const key = cellKey(point.x, point.y);
        const cell = this.cells.get(key);
        if (cell) cell.push(spot);
        else this.cells.set(key, [spot]);
      }
    }
    this.spots = spots;
  }

  static async load(assets: Assets): Promise<Roads> {
    return new Roads(await assets.json<RoadData>('traffic.json'));
  }

  path(id: number): Path {
    const found = this.paths[id];
    if (!found) throw new Error(`No traffic path ${id}`);
    return found;
  }

  spotAt(path: number, s: number): Spot {
    const from = this.firstSpot[path]!;
    const last = (this.firstSpot[path + 1] ?? this.spots.length) - 1;
    return this.spots[Math.max(from, Math.min(last, from + Math.round(s / SPOT_EVERY)))]!;
  }

  /** Spots within about `CELL` metres of a point. */
  *near(x: number, y: number): Generator<Spot> {
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) yield* this.cells.get(cellKey(x + i * CELL, y + j * CELL)) ?? [];
  }

  /** Which posts can be seen from a point, as a test by post. */
  viewFrom(x: number, y: number): (post: number) => boolean {
    const rows: number[] = [];
    const nearest = this.nearestPost(x, y);
    // Away from the roads, make do with what can be seen from every part of them that's about as near.
    const reach = nearest.distance > 13 ? nearest.distance + 25 : 13;
    this.posts.forEach(([px, py], i) => {
      if (i === nearest.index || Math.hypot(px - x, py - y) < reach) rows.push(i * this.stride);
    });
    return (post) => rows.some((row) => (this.sight[row + (post >> 3)]! & (128 >> (post & 7))) !== 0);
  }

  private nearestPost(x: number, y: number): { index: number; distance: number } {
    let [index, distance] = [-1, Infinity];
    for (let i = 0; i < this.posts.length; i++) {
      const [px, py] = this.posts[i]!;
      const d = Math.hypot(px - x, py - y);
      if (d < distance) [index, distance] = [i, d];
    }
    if (index < 0) throw new Error('There are no posts along the roads');
    return { index, distance };
  }
}

function cellKey(x: number, y: number): number {
  return (Math.floor(x / CELL) + 32768) * 65536 + Math.floor(y / CELL) + 32768;
}

function oneOf<const T extends readonly string[]>(options: T, value: string): T[number] {
  if (!options.includes(value)) throw new Error(`Traffic data says "${value}" where it should be one of ${options.join(', ')}`);
  return value;
}

/** An angle between -π and π. */
export function wrap(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}
