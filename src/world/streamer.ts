import { type TileAt, tileName, type WorldMeta } from './ground';

/** Something that a tile has, which loads and unloads as the car comes and goes. */
export interface TilePart {
  readonly name: string;
  /** Metres from the car within which tiles need it. */
  readonly within: number;
  /** Another part that has to be there first. */
  readonly after?: string;
  /** Fetch it and put it in place. */
  load(at: TileAt): Promise<void>;
  /** Take it away again. Only called once its load has finished. */
  unload(at: TileAt): void;
}

type State = 'loading' | 'loaded';

/** Metres further than it loads that a part is kept, so that going to and fro over a boundary doesn't load it over and over. */
const SLACK = 90;
const AT_ONCE = 3;
/** Milliseconds to wait after a failure, as a phone may be without signal for a while. */
const PAUSE = 4000;

/** Decides which parts of which tiles to load and unload, nearest first. */
export class Streamer {
  /** By part, then by tile. */
  private readonly states = new Map<string, Map<string, State>>();
  private loading = 0;
  private resting = false;
  private at = { x: 0, y: 0 };

  constructor(private readonly meta: WorldMeta, private readonly parts: readonly TilePart[], private readonly failed: (error: unknown) => void) {
    for (const part of parts) {
      if (part.after !== undefined && !this.states.has(part.after)) throw new Error(`"${part.name}" comes after "${part.after}", which isn't listed before it`);
      this.states.set(part.name, new Map());
    }
  }

  /** Load what's needed around a point, and let go of what's far from it. */
  update(x: number, y: number): void {
    this.at = { x, y };
    for (const part of [...this.parts].reverse()) {
      const states = this.states.get(part.name)!;
      for (const [name, state] of states) {
        const at = this.find(name);
        if (state !== 'loaded' || this.distance(at) <= part.within + SLACK || this.needed(part, name)) continue;
        part.unload(at);
        states.delete(name);
      }
    }
    this.fill();
  }

  /** Whether a part is there for every tile within some metres of a point. */
  ready(part: string, x: number, y: number, within: number): boolean {
    const states = this.states.get(part);
    if (!states) throw new Error(`There is no part called "${part}"`);
    return this.meta.tiles.every((at) => this.distance(at, x, y) > within || states.get(tileName(at)) === 'loaded');
  }

  private fill(): void {
    if (this.resting) return;
    const waiting = this.parts.flatMap((part, order) => this.meta.tiles
      .map((at) => ({ part, order, at, name: tileName(at), distance: this.distance(at) }))
      .filter(({ name, distance }) => distance <= part.within && !this.states.get(part.name)!.has(name) && (part.after === undefined || this.states.get(part.after)!.get(name) === 'loaded')));
    waiting.sort((a, b) => a.distance - b.distance || a.order - b.order);
    for (const { part, at, name } of waiting) {
      if (this.loading >= AT_ONCE) return;
      const states = this.states.get(part.name)!;
      states.set(name, 'loading');
      this.loading++;
      part.load(at).then(() => {
        states.set(name, 'loaded');
      }, (error: unknown) => {
        states.delete(name);
        this.failed(error);
        this.resting = true;
        setTimeout(() => {
          this.resting = false;
          this.fill();
        }, PAUSE);
      }).finally(() => {
        this.loading--;
        this.fill();
      });
    }
  }

  /** Whether something that's still there came after this. */
  private needed(part: TilePart, name: string): boolean {
    return this.parts.some((other) => other.after === part.name && this.states.get(other.name)!.has(name));
  }

  /** Metres from a point to the nearest part of a tile. */
  private distance([i, j]: TileAt, x = this.at.x, y = this.at.y): number {
    const { tile } = this.meta;
    return Math.hypot(Math.max(i * tile - x, 0, x - (i + 1) * tile), Math.max(j * tile - y, 0, y - (j + 1) * tile));
  }

  private find(name: string): TileAt {
    const [i, j] = name.split('_').map(Number);
    return [i!, j!];
  }
}
