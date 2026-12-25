import type { Assets } from '../assets';

/** traffic.json (v2 compact format), written by tools/world/traffic_data.py. */
export interface RoadData {
  readonly version: 2;
  readonly paths: readonly {
    readonly kind: string;
    readonly turn: string;
    /** The paths that can follow this one. */
    readonly then: readonly number[];
    /** How busy it is, for choosing between them. */
    readonly weight: number;
    readonly town: boolean;
    /** Whether a compact single-decker bus safely clears this path and can keep going from it. */
    readonly bus?: boolean;
    readonly length: number;
    /** Number of spline control points, stored sequentially in `control` and `speed`. */
    readonly n: number;
    /** Axis-aligned bounds [minX, minY, maxX, maxY], for spatial indexing before evaluating the spline. */
    readonly box: readonly [number, number, number, number];
    /** Evenly spaced heights, for paths that leave the area that Ground covers. */
    readonly z?: readonly number[];
  }[];
  /** Base64 binary: per path, int32 x0 (mm), int32 y0 (mm), then (n - 1) int16 (dx, dy) mm deltas. */
  readonly control: string;
  /** Base64 binary: uint8 comfortable speeds (0.1 m/s units), one byte per control point. */
  readonly speed: string;
  readonly zones: readonly (readonly [number, number, number, number, number, number, string])[];
  /** Base64 binary: int16 pairs (0.1 m units) of sight-line posts, spatially ordered. */
  readonly posts: string;
  /** Base64 binary: varint-encoded sparse visibility lists (count, then sorted index deltas per post). */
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

/** What the middle of a car's rear axle follows. Its spline is evaluated lazily on first use. */
export class Path {
  /** Paths that lead into this one. */
  readonly from: number[] = [];
  readonly crossings: Crossing[] = [];
  /** The path at the edge of the map that this one can only lead to, if that's so. */
  leadsOff: number | undefined;
  private xs: Float32Array | undefined;
  private ys: Float32Array | undefined;
  private angles: Float32Array | undefined;
  private bends: Float32Array | undefined;
  private speeds: Float32Array | undefined;

  constructor(
    readonly id: number,
    readonly kind: (typeof KINDS)[number],
    readonly turn: Turn,
    readonly then: readonly number[],
    readonly weight: number,
    readonly town: boolean,
    readonly bus: boolean,
    readonly length: number,
    readonly box: readonly [number, number, number, number],
    private readonly ctrlView: DataView,
    private readonly ctrlByteOffset: number,
    private readonly ctrlCount: number,
    private readonly speedBytes: Uint8Array,
    private readonly speedOffset: number,
    private readonly levels: readonly number[] | undefined,
  ) {}

  private prepare(): void {
    const n = this.ctrlCount;
    const cx = new Float64Array(n);
    const cy = new Float64Array(n);
    let pos = this.ctrlByteOffset;
    let ix = this.ctrlView.getInt32(pos, true);
    let iy = this.ctrlView.getInt32(pos + 4, true);
    pos += 8;
    cx[0] = ix * 0.001;
    cy[0] = iy * 0.001;
    for (let i = 1; i < n; i++) {
      ix += this.ctrlView.getInt16(pos, true);
      iy += this.ctrlView.getInt16(pos + 2, true);
      pos += 4;
      cx[i] = ix * 0.001;
      cy[i] = iy * 0.001;
    }

    const PER = 16;
    const count = (n - 3) * PER + 1;
    const px = new Float64Array(count);
    const py = new Float64Array(count);
    const pa = new Float64Array(count);
    const pb = new Float64Array(count);
    const ps = new Float64Array(count);
    for (let k = 0; k < count; k++) {
      const span = Math.min(Math.floor(k / PER), n - 4);
      const u = k / PER - span;
      const u2 = u * u;
      const u3 = u2 * u;
      const m = 1 - u;
      const w0 = m * m * m;
      const w1 = 3 * u3 - 6 * u2 + 4;
      const w2 = -3 * u3 + 3 * u2 + 3 * u + 1;
      const w3 = u3;
      const d0 = -(m * m);
      const d1 = 3 * u2 - 4 * u;
      const d2 = -3 * u2 + 2 * u + 1;
      const d3 = u2;
      const c0 = m;
      const c1 = 3 * u - 2;
      const c2 = -3 * u + 1;
      const c3 = u;

      const x0 = cx[span]!, x1 = cx[span + 1]!, x2 = cx[span + 2]!, x3 = cx[span + 3]!;
      const y0 = cy[span]!, y1 = cy[span + 1]!, y2 = cy[span + 2]!, y3 = cy[span + 3]!;
      const atx = (x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3) / 6;
      const aty = (y0 * w0 + y1 * w1 + y2 * w2 + y3 * w3) / 6;
      const byx = (x0 * d0 + x1 * d1 + x2 * d2 + x3 * d3) / 2;
      const byy = (y0 * d0 + y1 * d1 + y2 * d2 + y3 * d3) / 2;
      const onx = x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3;
      const ony = y0 * c0 + y1 * c1 + y2 * c2 + y3 * c3;

      px[k] = atx;
      py[k] = aty;
      const angle = Math.atan2(byy, byx);
      pa[k] = k ? pa[k - 1]! + wrap(angle - pa[k - 1]!) : angle;
      const spd = Math.hypot(byx, byy);
      pb[k] = (byx * ony - byy * onx) / (spd * spd * spd);
      ps[k] = k ? ps[k - 1]! + Math.hypot(atx - px[k - 1]!, aty - py[k - 1]!) : 0;
    }

    const total = ps[count - 1]!;
    if (Math.abs(total - this.length) > 0.08) {
      throw new Error(`Traffic path ${this.id} should be ${this.length} m long but is ${total.toFixed(2)} m`);
    }
    const steps = Math.ceil(total / STEP) + 1;
    const xs = new Float32Array(steps);
    const ys = new Float32Array(steps);
    const angles = new Float32Array(steps);
    const bends = new Float32Array(steps);
    const speeds = new Float32Array(steps);
    const spdOff = this.speedOffset;
    const spdBuf = this.speedBytes;
    for (let i = 0, k = 0; i < steps; i++) {
      const s = Math.min(i * STEP, total);
      while (k < count - 2 && ps[k + 1]! < s) k++;
      const t = (s - ps[k]!) / Math.max(ps[k + 1]! - ps[k]!, 1e-9);
      xs[i] = px[k]! + (px[k + 1]! - px[k]!) * t;
      ys[i] = py[k]! + (py[k + 1]! - py[k]!) * t;
      angles[i] = pa[k]! + (pa[k + 1]! - pa[k]!) * t;
      bends[i] = pb[k]! + (pb[k + 1]! - pb[k]!) * t;
      const place = (s / Math.max(total, 1e-9)) * (n - 1);
      const low = Math.min(Math.floor(place), n - 2);
      const s0 = spdBuf[spdOff + low]! * 0.1;
      const s1 = spdBuf[spdOff + low + 1]! * 0.1;
      speeds[i] = s0 + (s1 - s0) * (place - low);
    }
    this.xs = xs;
    this.ys = ys;
    this.angles = angles;
    this.bends = bends;
    this.speeds = speeds;
  }

  /** Fills in where the path is, `s` metres along. */
  at(s: number, out: Point): Point {
    if (!this.xs) this.prepare();
    const xs = this.xs!;
    const place = Math.max(0, Math.min(s, this.length)) / STEP;
    const i = Math.min(Math.floor(place), xs.length - 2);
    // The last step is shorter than the rest.
    const t = i === xs.length - 2 ? ((place - i) * STEP) / Math.max(this.length - i * STEP, 1e-9) : place - i;
    out.x = xs[i]! + (xs[i + 1]! - xs[i]!) * t;
    out.y = this.ys![i]! + (this.ys![i + 1]! - this.ys![i]!) * t;
    out.angle = this.angles![i]! + (this.angles![i + 1]! - this.angles![i]!) * t;
    out.bend = this.bends![i]! + (this.bends![i + 1]! - this.bends![i]!) * t;
    return out;
  }

  /** Height above sea level, where Ground doesn't know it. */
  height(s: number): number | undefined {
    if (!this.levels) return undefined;
    const place = Math.max(0, Math.min(s / Math.max(this.length, 1e-9), 1)) * (this.levels.length - 1);
    const i = Math.min(Math.floor(place), this.levels.length - 2);
    return this.levels[i]! + (this.levels[i + 1]! - this.levels[i]!) * (place - i);
  }

  /** A comfortable speed there, m/s. */
  speed(s: number): number {
    if (!this.speeds) this.prepare();
    const speeds = this.speeds!;
    return speeds[Math.max(0, Math.min(speeds.length - 1, Math.round(s / STEP)))]!;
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
const POST_CELL = 32;
const PATH_CELL = 64;
const SPOT_EVERY = 2;

/** The lanes that traffic drives along, where they get in each other's way, and what can be seen from where. */
export class Roads {
  readonly paths: readonly Path[];
  readonly zones: readonly Zone[];
  private readonly postX: Float32Array;
  private readonly postY: Float32Array;
  private readonly postGrid = new Map<number, number[]>();
  private readonly pathGrid = new Map<number, number[]>();
  private readonly seenBytes: Uint8Array;
  private readonly seenOffsets: Uint32Array;
  private readonly pathSpots: (Spot[] | undefined)[];
  private readonly indexedPath: Uint8Array;
  private readonly cells = new Map<number, Spot[]>();
  private allSpotsCache: readonly Spot[] | undefined;

  constructor(data: RoadData) {
    if (data.version !== 2) throw new Error(`Unsupported traffic.json version: ${String((data as { version?: unknown }).version)}`);
    const ctrlBytes = decodeBase64(data.control);
    const ctrlView = new DataView(ctrlBytes.buffer, ctrlBytes.byteOffset, ctrlBytes.byteLength);
    const speedBytes = decodeBase64(data.speed);
    const count = data.paths.length;

    let ctrlPos = 0;
    let speedPos = 0;
    this.paths = data.paths.map((p, i) => {
      if (p.n < 4 || p.then.some((t) => !(t in data.paths))) throw new Error(`Traffic path ${i} is broken`);
      const needCtrl = 8 + (p.n - 1) * 4;
      if (ctrlPos + needCtrl > ctrlBytes.byteLength || speedPos + p.n > speedBytes.byteLength) {
        throw new Error(`Traffic path ${i} overflows packed buffers`);
      }
      const path = new Path(
        i, oneOf(KINDS, p.kind), oneOf(TURNS, p.turn), p.then, p.weight, p.town, Boolean(p.bus),
        p.length, p.box, ctrlView, ctrlPos, p.n, speedBytes, speedPos, p.z,
      );
      ctrlPos += needCtrl;
      speedPos += p.n;
      return path;
    });
    if (ctrlPos !== ctrlBytes.byteLength || speedPos !== speedBytes.byteLength) {
      throw new Error('Traffic packed buffer size does not match path metadata');
    }

    for (const path of this.paths) {
      for (const next of path.then) this.paths[next]!.from.push(path.id);
      const [x0, y0, x1, y1] = path.box;
      const cx0 = Math.floor(x0 / PATH_CELL);
      const cy0 = Math.floor(y0 / PATH_CELL);
      const cx1 = Math.floor(x1 / PATH_CELL);
      const cy1 = Math.floor(y1 / PATH_CELL);
      for (let cx = cx0; cx <= cx1; cx++) {
        for (let cy = cy0; cy <= cy1; cy++) {
          const key = gridKey(cx, cy);
          const list = this.pathGrid.get(key);
          if (list) list.push(path.id);
          else this.pathGrid.set(key, [path.id]);
        }
      }
    }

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

    // Decode posts and index into spatial grid.
    const postBytes = decodeBase64(data.posts);
    if (postBytes.byteLength % 4 !== 0) throw new Error('Traffic posts buffer has invalid length');
    const postCount = postBytes.byteLength / 4;
    if (postCount === 0) throw new Error('There are no posts along the roads');
    const postView = new DataView(postBytes.buffer, postBytes.byteOffset, postBytes.byteLength);
    this.postX = new Float32Array(postCount);
    this.postY = new Float32Array(postCount);
    for (let i = 0; i < postCount; i++) {
      const px = postView.getInt16(i * 4, true) * 0.1;
      const py = postView.getInt16(i * 4 + 2, true) * 0.1;
      this.postX[i] = px;
      this.postY[i] = py;
      const key = gridKey(Math.floor(px / POST_CELL), Math.floor(py / POST_CELL));
      const list = this.postGrid.get(key);
      if (list) list.push(i);
      else this.postGrid.set(key, [i]);
    }

    // Index sparse visibility byte offsets per post (linear scan, a few milliseconds).
    this.seenBytes = decodeBase64(data.seen);
    this.seenOffsets = new Uint32Array(postCount + 1);
    let at = 0;
    const bytes = this.seenBytes;
    const len = bytes.length;
    for (let i = 0; i < postCount; i++) {
      this.seenOffsets[i] = at;
      let n = 0;
      let shift = 0;
      while (at < len) {
        const b = bytes[at++]!;
        n |= (b & 0x7f) << shift;
        if ((b & 0x80) === 0) break;
        shift += 7;
      }
      for (let k = 0; k < n; k++) {
        while (at < len && (bytes[at++]! & 0x80) !== 0) {
          /* skip varint */
        }
      }
    }
    if (at !== len) throw new Error(`Traffic sight stream ended at ${at}, expected ${len}`);
    this.seenOffsets[postCount] = at;

    this.pathSpots = new Array(count);
    this.indexedPath = new Uint8Array(count);
  }

  static async load(assets: Assets): Promise<Roads> {
    return new Roads(await assets.json<RoadData>('traffic.json'));
  }

  path(id: number): Path {
    const found = this.paths[id];
    if (!found) throw new Error(`No traffic path ${id}`);
    return found;
  }

  /** Every couple of metres along every path, materialised lazily when tests iterate the full network. */
  get spots(): readonly Spot[] {
    if (!this.allSpotsCache) {
      const all: Spot[] = [];
      for (let i = 0; i < this.paths.length; i++) {
        const list = this.ensurePathSpots(i);
        for (let k = 0; k < list.length; k++) all.push(list[k]!);
      }
      this.allSpotsCache = all;
    }
    return this.allSpotsCache;
  }

  spotAt(path: number, s: number): Spot {
    const list = this.ensurePathSpots(path);
    const idx = Math.max(0, Math.min(list.length - 1, Math.round(s / SPOT_EVERY)));
    return list[idx]!;
  }

  /** Paths whose bounding box comes within `radius` metres of (x, y). */
  pathsNear(x: number, y: number, radius: number): Path[] {
    const cx0 = Math.floor((x - radius) / PATH_CELL);
    const cy0 = Math.floor((y - radius) / PATH_CELL);
    const cx1 = Math.floor((x + radius) / PATH_CELL);
    const cy1 = Math.floor((y + radius) / PATH_CELL);
    const seen = new Set<number>();
    const out: Path[] = [];
    for (let cx = cx0; cx <= cx1; cx++) {
      for (let cy = cy0; cy <= cy1; cy++) {
        const bucket = this.pathGrid.get(gridKey(cx, cy));
        if (!bucket) continue;
        for (let k = 0; k < bucket.length; k++) {
          const id = bucket[k]!;
          if (seen.has(id)) continue;
          seen.add(id);
          const p = this.paths[id]!;
          const [bx0, by0, bx1, by1] = p.box;
          if (bx1 >= x - radius && bx0 <= x + radius && by1 >= y - radius && by0 <= y + radius) out.push(p);
        }
      }
    }
    return out;
  }

  /** Spots within about `CELL` metres of a point, indexing nearby paths on demand. */
  *near(x: number, y: number): Generator<Spot> {
    const nearby = this.pathsNear(x, y, CELL * 2);
    for (let k = 0; k < nearby.length; k++) this.ensurePathIndexed(nearby[k]!.id);
    const ci = Math.floor(x / CELL);
    const cj = Math.floor(y / CELL);
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) yield* this.cells.get(gridKey(ci + i, cj + j)) ?? [];
  }

  /** Which posts can be seen from a point, as a fast O(1) test by post. */
  viewFrom(x: number, y: number): (post: number) => boolean {
    const nearest = this.nearestPost(x, y);
    // Away from the roads, make do with what can be seen from every part of them that's about as near.
    const reach = nearest.distance > 13 ? nearest.distance + 25 : 13;
    const sources = this.postsWithin(x, y, reach);
    if (!sources.includes(nearest.index)) sources.push(nearest.index);
    const visible = new Set<number>();
    const bytes = this.seenBytes;
    for (let s = 0; s < sources.length; s++) {
      let at = this.seenOffsets[sources[s]!]!;
      let n = 0;
      let shift = 0;
      while (true) {
        const b = bytes[at++]!;
        n |= (b & 0x7f) << shift;
        if ((b & 0x80) === 0) break;
        shift += 7;
      }
      let idx = 0;
      for (let k = 0; k < n; k++) {
        let delta = 0;
        let sh = 0;
        while (true) {
          const b = bytes[at++]!;
          delta |= (b & 0x7f) << sh;
          if ((b & 0x80) === 0) break;
          sh += 7;
        }
        idx += delta;
        visible.add(idx);
      }
    }
    return (post: number) => visible.has(post);
  }

  private ensurePathSpots(pathId: number): Spot[] {
    let list = this.pathSpots[pathId];
    if (list) return list;
    const path = this.paths[pathId]!;
    list = [];
    const point: Point = { x: 0, y: 0, angle: 0, bend: 0 };
    for (let s = 0; s <= path.length; s += SPOT_EVERY) {
      path.at(s, point);
      list.push({ path: pathId, s, post: this.nearestPost(point.x, point.y).index });
    }
    this.pathSpots[pathId] = list;
    return list;
  }

  private ensurePathIndexed(pathId: number): void {
    if (this.indexedPath[pathId]) return;
    this.indexedPath[pathId] = 1;
    const path = this.paths[pathId]!;
    const spots = this.ensurePathSpots(pathId);
    const point: Point = { x: 0, y: 0, angle: 0, bend: 0 };
    for (let k = 0; k < spots.length; k++) {
      const spot = spots[k]!;
      path.at(spot.s, point);
      const key = gridKey(Math.floor(point.x / CELL), Math.floor(point.y / CELL));
      const cell = this.cells.get(key);
      if (cell) cell.push(spot);
      else this.cells.set(key, [spot]);
    }
  }

  private postsWithin(x: number, y: number, radius: number): number[] {
    const cx0 = Math.floor((x - radius) / POST_CELL);
    const cy0 = Math.floor((y - radius) / POST_CELL);
    const cx1 = Math.floor((x + radius) / POST_CELL);
    const cy1 = Math.floor((y + radius) / POST_CELL);
    const r2 = radius * radius;
    const out: number[] = [];
    for (let cx = cx0; cx <= cx1; cx++) {
      for (let cy = cy0; cy <= cy1; cy++) {
        const bucket = this.postGrid.get(gridKey(cx, cy));
        if (!bucket) continue;
        for (let k = 0; k < bucket.length; k++) {
          const i = bucket[k]!;
          const dx = this.postX[i]! - x;
          const dy = this.postY[i]! - y;
          if (dx * dx + dy * dy <= r2) out.push(i);
        }
      }
    }
    return out;
  }

  private nearestPost(x: number, y: number): { index: number; distance: number } {
    const cx = Math.floor(x / POST_CELL);
    const cy = Math.floor(y / POST_CELL);
    let bestIdx = -1;
    let bestD2 = Infinity;
    for (let ring = 0; ring <= 12; ring++) {
      for (let dx = -ring; dx <= ring; dx++) {
        for (let dy = -ring; dy <= ring; dy++) {
          if (ring > 0 && Math.abs(dx) < ring && Math.abs(dy) < ring) continue;
          const bucket = this.postGrid.get(gridKey(cx + dx, cy + dy));
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const i = bucket[k]!;
            const rx = this.postX[i]! - x;
            const ry = this.postY[i]! - y;
            const d2 = rx * rx + ry * ry;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestIdx = i;
            }
          }
        }
      }
      if (bestIdx >= 0 && bestD2 <= ((ring + 0.5) * POST_CELL) ** 2) {
        return { index: bestIdx, distance: Math.sqrt(bestD2) };
      }
    }
    // Fallback if player is very far from every road.
    for (let i = 0; i < this.postX.length; i++) {
      const rx = this.postX[i]! - x;
      const ry = this.postY[i]! - y;
      const d2 = rx * rx + ry * ry;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) throw new Error('There are no posts along the roads');
    return { index: bestIdx, distance: Math.sqrt(bestD2) };
  }
}

function decodeBase64(text: string): Uint8Array {
  const binary = atob(text);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
  return out;
}

function gridKey(cx: number, cy: number): number {
  return (cx + 32768) * 65536 + (cy + 32768);
}

function oneOf<const T extends readonly string[]>(options: T, value: string): T[number] {
  if (!options.includes(value)) throw new Error(`Traffic data says "${value}" where it should be one of ${options.join(', ')}`);
  return value;
}

/** An angle between -π and π. */
export function wrap(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}
