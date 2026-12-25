import type { CarLook } from './cars';
import type { PeoplePlaces } from '../people/types';
import type { ParkedCar } from './parked';

type Wall = readonly [x1: number, y1: number, x2: number, y2: number];
export type TileAt = readonly [i: number, j: number];

/** world.json: what's known of the whole world from the start. NOTES.md describes the files. */
export interface WorldMeta {
  /** Metres along each side of a tile. Tile [i, j] has its south-west corner at [i, j] times this. */
  readonly tile: number;
  readonly tiles: readonly TileAt[];
  readonly heights: { readonly cell: number; readonly scale: number };
  /** Pavements stand this far above the road, on a finer grid. */
  readonly kerb: { readonly cell: number; readonly height: number };
  readonly spawn: { readonly x: number; readonly y: number; readonly heading: number };
  /** Named drives along the roads, as [x, y] points, for tests and tools. */
  readonly routes: Readonly<Record<string, readonly (readonly [number, number])[]>>;
  /** What the moving traffic looks like. */
  readonly cars: readonly CarLook[];
}

/** I_J.json: what stands on a tile. */
export interface TileFacts {
  /** The height that the tile's others are measured from. */
  readonly z: number;
  /** Everything solid that touches it. */
  readonly walls: readonly Wall[];
  readonly parked: readonly ParkedCar[];
  readonly people: PeoplePlaces;
}

export const tileName = ([i, j]: TileAt): string => `${i}_${j}`;

/** Walls are looked up by squares this wide. */
const BUCKET = 8;
/** How far inside the edge of the world a car is stopped. */
const EDGE = 2;

/** The heights and surfaces of one tile, whose outer rows are its neighbours' too. */
interface Patch {
  readonly z: number;
  readonly heights: Uint16Array;
  /** Bits: whether each point is pavement, and whether it's laid in setts. */
  readonly raised: Uint8Array;
  readonly setts: Uint8Array;
}

/** The drivable surface and the solid things on it, for the tiles that are loaded. */
export class Ground {
  private readonly patches = new Map<string, Patch>();
  private readonly buckets = new Map<number, Map<string, Wall[]>>();
  private readonly neighbourhoods = new Map<number, readonly Wall[]>();
  private readonly known: ReadonlySet<string>;
  /** Points along each side of a tile. */
  private readonly coarse: number;
  private readonly fine: number;

  constructor(readonly meta: WorldMeta) {
    this.known = new Set(meta.tiles.map(tileName));
    this.coarse = meta.tile / meta.heights.cell + 1;
    this.fine = meta.tile / meta.kerb.cell + 1;
    if (!Number.isInteger(this.coarse) || !Number.isInteger(this.fine)) throw new Error('A tile has to be a whole number of cells across');
  }

  /** `bytes` is the tile's .bin file. */
  add(at: TileAt, { z, walls }: Pick<TileFacts, 'z' | 'walls'>, bytes: ArrayBuffer): void {
    const name = tileName(at);
    if (!this.known.has(name) || this.patches.has(name)) throw new Error(`Tile ${name} isn't in the world, or is loaded already`);
    const [heights, bits] = [this.coarse ** 2, Math.ceil(this.fine ** 2 / 8)];
    if (bytes.byteLength !== heights * 2 + bits * 2) throw new Error(`Tile ${name} has ${bytes.byteLength} bytes of ground, expected ${heights * 2 + bits * 2}`);
    this.patches.set(name, { z, heights: new Uint16Array(bytes, 0, heights), raised: new Uint8Array(bytes, heights * 2, bits), setts: new Uint8Array(bytes, heights * 2 + bits, bits) });
    for (const wall of [...walls, ...this.edges(at)]) {
      const [x1, y1, x2, y2] = wall;
      for (let i = Math.floor(Math.min(x1, x2) / BUCKET); i <= Math.floor(Math.max(x1, x2) / BUCKET); i++) {
        for (let j = Math.floor(Math.min(y1, y2) / BUCKET); j <= Math.floor(Math.max(y1, y2) / BUCKET); j++) {
          const key = this.key(i, j);
          const bucket = this.buckets.get(key) ?? new Map<string, Wall[]>();
          this.buckets.set(key, bucket);
          const list = bucket.get(name);
          if (list) list.push(wall);
          else bucket.set(name, [wall]);
        }
      }
    }
    this.neighbourhoods.clear();
  }

  remove(at: TileAt): void {
    const name = tileName(at);
    if (!this.patches.delete(name)) throw new Error(`Tile ${name} isn't loaded`);
    for (const [key, bucket] of this.buckets) if (bucket.delete(name) && !bucket.size) this.buckets.delete(key);
    this.neighbourhoods.clear();
  }

  /** Whether the ground is loaded here. */
  has(x: number, y: number): boolean {
    return this.patches.has(this.nameAt(x, y));
  }

  /** Whether there's any world here, loaded or not. */
  exists(x: number, y: number): boolean {
    return this.known.has(this.nameAt(x, y));
  }

  /** Height above sea level. */
  height(x: number, y: number): number {
    const { heights, kerb, tile } = this.meta;
    const patch = this.patch(x, y);
    const [across, up] = [x - Math.floor(x / tile) * tile, y - Math.floor(y / tile) * tile];
    const ground = patch.z + bilinear((k) => patch.heights[k]!, this.coarse, across / heights.cell, up / heights.cell) * heights.scale;
    return ground + bilinear((k) => bit(patch.raised, k), this.fine, across / kerb.cell, up / kerb.cell) * kerb.height;
  }

  /** Height above sea level, or something else where the ground isn't loaded. */
  heightOr(x: number, y: number, otherwise: number): number {
    return this.has(x, y) ? this.height(x, y) : otherwise;
  }

  /** Whether a point is up on the pavement, as far as is loaded. */
  paved(x: number, y: number): boolean {
    return this.marked('raised', x, y);
  }

  /** Whether a point is on a road laid in setts. */
  cobbled(x: number, y: number): boolean {
    return this.marked('setts', x, y);
  }

  /** Walls that might touch a circle of up to one bucket's radius. Each neighbourhood is worked out once, the first time. */
  wallsNear(x: number, y: number): readonly Wall[] {
    const ci = Math.floor(x / BUCKET);
    const cj = Math.floor(y / BUCKET);
    const key = this.key(ci, cj);
    let near = this.neighbourhoods.get(key);
    if (!near) {
      const found = new Set<Wall>();
      for (let i = ci - 1; i <= ci + 1; i++) for (let j = cj - 1; j <= cj + 1; j++) for (const list of this.buckets.get(this.key(i, j))?.values() ?? []) for (const wall of list) found.add(wall);
      near = [...found];
      this.neighbourhoods.set(key, near);
    }
    return near;
  }

  private marked(kind: 'raised' | 'setts', x: number, y: number): boolean {
    const patch = this.patches.get(this.nameAt(x, y));
    if (!patch) return false;
    const { tile, kerb } = this.meta;
    return bilinear((k) => bit(patch[kind], k), this.fine, (x - Math.floor(x / tile) * tile) / kerb.cell, (y - Math.floor(y / tile) * tile) / kerb.cell) > 0.5;
  }

  private patch(x: number, y: number): Patch {
    const found = this.patches.get(this.nameAt(x, y));
    if (!found) throw new Error(`The ground at ${x.toFixed(0)}, ${y.toFixed(0)} isn't loaded`);
    return found;
  }

  private nameAt(x: number, y: number): string {
    return tileName([Math.floor(x / this.meta.tile), Math.floor(y / this.meta.tile)]);
  }

  /** Walls along the sides that have no tile beyond them. */
  private edges([i, j]: TileAt): Wall[] {
    const { tile } = this.meta;
    const [x0, y0, x1, y1] = [i * tile, j * tile, (i + 1) * tile, (j + 1) * tile];
    const sides: [TileAt, Wall][] = [
      [[i - 1, j], [x0 + EDGE, y0, x0 + EDGE, y1]], [[i + 1, j], [x1 - EDGE, y0, x1 - EDGE, y1]],
      [[i, j - 1], [x0, y0 + EDGE, x1, y0 + EDGE]], [[i, j + 1], [x0, y1 - EDGE, x1, y1 - EDGE]],
    ];
    return sides.filter(([beyond]) => !this.known.has(tileName(beyond))).map(([, wall]) => wall);
  }

  private key(i: number, j: number): number {
    return (i + 32768) * 65536 + (j + 32768);
  }
}

const bit = (bits: Uint8Array, k: number): number => (bits[k >> 3]! >> (7 - (k & 7))) & 1;

/** Between the four nearest points of a square grid with `side` points along each side. */
function bilinear(at: (k: number) => number, side: number, across: number, up: number): number {
  const i = Math.min(Math.floor(across), side - 2);
  const j = Math.min(Math.floor(up), side - 2);
  const k = j * side + i;
  const [u, v] = [across - i, up - j];
  const low = at(k) + (at(k + 1) - at(k)) * u;
  const high = at(k + side) + (at(k + side + 1) - at(k + side)) * u;
  return low + (high - low) * v;
}
