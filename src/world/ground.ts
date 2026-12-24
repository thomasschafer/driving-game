/** The drivable surface and the solid things on it, exported by tools/build_world.py. */
export interface GroundMeta {
  readonly x0: number;
  readonly y0: number;
  readonly cell: number;
  readonly cols: number;
  readonly rows: number;
  readonly zMin: number;
  readonly zScale: number;
  /** Wall segments as [x1, y1, x2, y2]. */
  readonly walls: readonly (readonly [number, number, number, number])[];
  /** The main road, as [x, y] points from Bridge Road to Church Street. */
  readonly route: readonly (readonly [number, number])[];
  readonly spawn: { readonly x: number; readonly y: number; readonly heading: number };
}

const BUCKET = 8;

export class Ground {
  private readonly buckets = new Map<number, (readonly [number, number, number, number])[]>();

  constructor(readonly meta: GroundMeta, private readonly heights: Uint16Array) {
    if (heights.length !== meta.cols * meta.rows) {
      throw new Error(`Ground heights have ${heights.length} cells, expected ${meta.cols * meta.rows}`);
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

  static async load(base: string): Promise<Ground> {
    const [meta, heights] = await Promise.all([fetchOk(`${base}/ground.json`), fetchOk(`${base}/ground.bin`)]);
    return new Ground((await meta.json()) as GroundMeta, new Uint16Array(await heights.arrayBuffer()));
  }

  /** Height above sea level, bilinearly interpolated and clamped at the edges. */
  height(x: number, y: number): number {
    const { x0, y0, cell, cols, rows, zMin, zScale } = this.meta;
    const u = Math.min(Math.max((x - x0) / cell, 0), cols - 1.001);
    const v = Math.min(Math.max((y - y0) / cell, 0), rows - 1.001);
    const i = Math.floor(u);
    const j = Math.floor(v);
    const at = (c: number, r: number) => this.heights[r * cols + c]!;
    const low = at(i, j) + (at(i + 1, j) - at(i, j)) * (u - i);
    const high = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * (u - i);
    return zMin + (low + (high - low) * (v - j)) * zScale;
  }

  /** Walls that might touch a circle of up to one bucket's radius. */
  *wallsNear(x: number, y: number): Generator<readonly [number, number, number, number]> {
    const ci = Math.floor(x / BUCKET);
    const cj = Math.floor(y / BUCKET);
    const seen = new Set<readonly number[]>();
    for (let i = ci - 1; i <= ci + 1; i++) {
      for (let j = cj - 1; j <= cj + 1; j++) {
        for (const wall of this.buckets.get(this.key(i, j)) ?? []) {
          if (seen.has(wall)) continue;
          seen.add(wall);
          yield wall;
        }
      }
    }
  }

  private key(i: number, j: number): number {
    return (i + 32768) * 65536 + (j + 32768);
  }
}

export async function fetchOk(url: string): Promise<Response> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status} ${res.statusText}`);
  return res;
}
