import type { Assets } from '../assets';

/** The drivable surface and the solid things on it, exported by tools/build_world.py. */
export interface GroundMeta {
  readonly x0: number;
  readonly y0: number;
  readonly cell: number;
  readonly cols: number;
  readonly rows: number;
  readonly zMin: number;
  readonly zScale: number;
  /** Pavements stand this far above the road, on a finer grid from the same corner. */
  readonly kerb: { readonly height: number; readonly cell: number; readonly cols: number; readonly rows: number };
  /** Wall segments as [x1, y1, x2, y2]. */
  readonly walls: readonly (readonly [number, number, number, number])[];
  /** The driven roads' centre lines, as [x, y] points. */
  readonly routes: Readonly<Record<string, readonly (readonly [number, number])[]>>;
  /** Every road nearby, for the map. */
  readonly map: readonly (readonly (readonly [number, number])[])[];
  /** Where the road is laid in setts: this far either side of a line. */
  readonly setts: { readonly line: readonly (readonly [number, number])[]; readonly reach: number };
  readonly spawn: { readonly x: number; readonly y: number; readonly heading: number };
}

type Wall = readonly [number, number, number, number];

const BUCKET = 8;

export class Ground {
  private readonly buckets = new Map<number, Wall[]>();
  private readonly neighbourhoods = new Map<number, readonly Wall[]>();

  /** `raised` has a 1 for each cell of pavement. */
  constructor(readonly meta: GroundMeta, private readonly heights: Uint16Array, private readonly raised: Uint8Array) {
    if (heights.length !== meta.cols * meta.rows) {
      throw new Error(`Ground heights have ${heights.length} cells, expected ${meta.cols * meta.rows}`);
    }
    if (raised.length !== meta.kerb.cols * meta.kerb.rows) {
      throw new Error(`The kerb map has ${raised.length} cells, expected ${meta.kerb.cols * meta.kerb.rows}`);
    }
    for (const wall of meta.walls) {
      const [x1, y1, x2, y2] = wall;
      for (let i = Math.floor(Math.min(x1, x2) / BUCKET); i <= Math.floor(Math.max(x1, x2) / BUCKET); i++) {
        for (let j = Math.floor(Math.min(y1, y2) / BUCKET); j <= Math.floor(Math.max(y1, y2) / BUCKET); j++) {
          const key = this.key(i, j);
          const list = this.buckets.get(key);
          if (list) list.push(wall);
          else this.buckets.set(key, [wall]);
        }
      }
    }
  }

  static async load(assets: Assets): Promise<Ground> {
    const [meta, heights, raised] = await Promise.all([assets.json<GroundMeta>('ground.json'), assets.bytes('ground.bin'), assets.mask('kerb.png')]);
    return new Ground(meta, new Uint16Array(heights), raised);
  }

  /** Height above sea level, clamped at the edges. */
  height(x: number, y: number): number {
    const { x0, y0, cell, cols, rows, zMin, zScale, kerb } = this.meta;
    const ground = zMin + bilinear(this.heights, cols, rows, (x - x0) / cell, (y - y0) / cell) * zScale;
    return ground + bilinear(this.raised, kerb.cols, kerb.rows, (x - x0) / kerb.cell, (y - y0) / kerb.cell) * kerb.height;
  }

  /** Whether a point is up on the pavement, as far as the map goes. */
  paved(x: number, y: number): boolean {
    const { x0, y0, kerb } = this.meta;
    const [across, up] = [(x - x0) / kerb.cell, (y - y0) / kerb.cell];
    if (across < 0 || up < 0 || across > kerb.cols - 1 || up > kerb.rows - 1) return false;
    return bilinear(this.raised, kerb.cols, kerb.rows, across, up) > 0.5;
  }

  /** Whether a point is on a road laid in setts. */
  cobbled(x: number, y: number): boolean {
    const { line, reach } = this.meta.setts;
    for (let i = 1; i < line.length; i++) {
      const [ax, ay] = line[i - 1]!;
      const [bx, by] = line[i]!;
      const [wx, wy] = [bx - ax, by - ay];
      const along = ((x - ax) * wx + (y - ay) * wy) / (wx * wx + wy * wy);
      if (along < 0 || along > 1) continue;
      if (Math.hypot(x - ax - along * wx, y - ay - along * wy) < reach) return !this.paved(x, y);
    }
    return false;
  }

  /** Walls that might touch a circle of up to one bucket's radius. Each neighbourhood is worked out once, the first time. */
  wallsNear(x: number, y: number): readonly Wall[] {
    const ci = Math.floor(x / BUCKET);
    const cj = Math.floor(y / BUCKET);
    const key = this.key(ci, cj);
    let near = this.neighbourhoods.get(key);
    if (!near) {
      const found = new Set<Wall>();
      for (let i = ci - 1; i <= ci + 1; i++) for (let j = cj - 1; j <= cj + 1; j++) for (const wall of this.buckets.get(this.key(i, j)) ?? []) found.add(wall);
      near = [...found];
      this.neighbourhoods.set(key, near);
    }
    return near;
  }

  private key(i: number, j: number): number {
    return (i + 32768) * 65536 + (j + 32768);
  }
}

function bilinear(grid: Uint16Array | Uint8Array, cols: number, rows: number, across: number, up: number): number {
  const u = Math.min(Math.max(across, 0), cols - 1.001);
  const v = Math.min(Math.max(up, 0), rows - 1.001);
  const i = Math.floor(u);
  const j = Math.floor(v);
  const at = (c: number, r: number) => grid[r * cols + c]!;
  const low = at(i, j) + (at(i + 1, j) - at(i, j)) * (u - i);
  const high = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * (u - i);
  return low + (high - low) * (v - j);
}
