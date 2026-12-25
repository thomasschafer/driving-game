import type { ChatPair, PavementLane, PeoplePlaces, StandSpot, TreeTrunk } from './types';

export interface LaneMeasure {
  readonly lane: PavementLane;
  readonly cumLen: readonly number[];
  readonly totalLength: number;
  readonly midX: number;
  readonly midY: number;
  readonly radius: number;
}

const TREE_BUCKET = 12;

/** Where people can walk and stand, on the tiles that are loaded. */
export class Places {
  private readonly tiles = new Map<string, { readonly lanes: readonly LaneMeasure[]; readonly spots: readonly StandSpot[]; readonly chats: readonly ChatPair[]; readonly trees: readonly TreeTrunk[] }>();
  private readonly buckets = new Map<number, TreeTrunk[]>();
  lanes: readonly LaneMeasure[] = [];
  spots: readonly StandSpot[] = [];
  chats: readonly ChatPair[] = [];

  add(tile: string, { lanes, spots, chats, trees }: PeoplePlaces): void {
    this.tiles.set(tile, { lanes: lanes.map(measureLane), spots, chats, trees });
    this.gather();
  }

  remove(tile: string): void {
    if (!this.tiles.delete(tile)) throw new Error(`Nobody's places on tile ${tile} are loaded`);
    this.gather();
  }

  treesNear(x: number, y: number): TreeTrunk[] {
    const [ci, cj] = [Math.floor(x / TREE_BUCKET), Math.floor(y / TREE_BUCKET)];
    const out: TreeTrunk[] = [];
    for (let i = ci - 1; i <= ci + 1; i++) for (let j = cj - 1; j <= cj + 1; j++) out.push(...(this.buckets.get(bucketKey(i, j)) ?? []));
    return out;
  }

  private gather(): void {
    const all = [...this.tiles.values()];
    this.lanes = all.flatMap((t) => t.lanes);
    this.spots = all.flatMap((t) => t.spots);
    this.chats = all.flatMap((t) => t.chats);
    this.buckets.clear();
    for (const tree of all.flatMap((t) => t.trees)) {
      const key = bucketKey(Math.floor(tree[0] / TREE_BUCKET), Math.floor(tree[1] / TREE_BUCKET));
      const list = this.buckets.get(key);
      if (list) list.push(tree);
      else this.buckets.set(key, [tree]);
    }
  }
}

function bucketKey(i: number, j: number): number {
  return (i + 32768) * 65536 + (j + 32768);
}

function measureLane(lane: PavementLane): LaneMeasure {
  const cumLen = [0];
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < lane.points.length; i++) {
    const [x, y] = lane.points[i]!;
    sumX += x;
    sumY += y;
    if (i > 0) {
      const [px, py] = lane.points[i - 1]!;
      cumLen.push(cumLen[i - 1]! + Math.hypot(x - px, y - py));
    }
  }
  const midX = sumX / lane.points.length;
  const midY = sumY / lane.points.length;
  let radius = 0;
  for (const [x, y] of lane.points) radius = Math.max(radius, Math.hypot(x - midX, y - midY));
  return { lane, cumLen, totalLength: cumLen[cumLen.length - 1]!, midX, midY, radius };
}
