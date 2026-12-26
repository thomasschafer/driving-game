/** What to draw, by how powerful the device is likely to be. */
export interface Quality {
  readonly carModel: string;
  /** What only shows from close by: flakes in the paint, and tyres that swell at the road. */
  readonly carDetail: boolean;
  readonly smallTextures: boolean;
  readonly anisotropy: number;
  readonly shadowSize: number;
  readonly shadowCascades: number;
  readonly shadowDistance: number;
  /** Whether shadows soften with distance from what casts them. */
  readonly softShadows: boolean;
  readonly reflectionSize: number;
  /** Whether to follow the car's reflected rays step by step, which keeps things close by from looking torn. */
  readonly reflectionWalk: boolean;
  /** Frames between redrawing faces of the reflection. */
  readonly reflectionInterval: number;
  /** Multiplies how far away small details are drawn. */
  readonly detailRange: number;
  /** The same for detailed trees, which cost the most. */
  readonly treeRange: number;
  /** The share of distant trees that are drawn. */
  readonly woodland: number;
  /** Metres from the car within which streets are drawn in full. */
  readonly streetRange: number;
  readonly effects: boolean;
  /** Moving cars kept going, of which about two thirds are within 250 m. */
  readonly traffic: number;
  /** Pedestrians kept active within `peopleRange` metres of the camera. */
  readonly people: number;
  /** Maximum number of pedestrians drawn with the detailed near model. */
  readonly peopleNear: number;
  readonly peopleRange: number;
  readonly peopleDetailRange: number;
}

export const LEVELS = ['low', 'medium', 'high', 'ultra'] as const;
export type Level = (typeof LEVELS)[number];

/** Things that can be set apart from each other, each with what it means at some levels. */
const GROUPS = {
  car: { low: { carModel: 'ex90-lite.glb', carDetail: false }, high: { carModel: 'ex90.glb', carDetail: true } },
  textures: { low: { smallTextures: true, anisotropy: 4 }, high: { smallTextures: false, anisotropy: 8 } },
  shadows: {
    low: { shadowSize: 1024, shadowCascades: 2, shadowDistance: 80, softShadows: false },
    medium: { shadowSize: 2048, shadowCascades: 2, shadowDistance: 110, softShadows: false },
    high: { shadowSize: 2048, shadowCascades: 3, shadowDistance: 170, softShadows: true },
    ultra: { shadowSize: 4096, shadowCascades: 3, shadowDistance: 220, softShadows: true },
  },
  reflections: {
    low: { reflectionSize: 128, reflectionWalk: false, reflectionInterval: 2 },
    medium: { reflectionSize: 256, reflectionWalk: false, reflectionInterval: 2 },
    high: { reflectionSize: 768, reflectionWalk: true, reflectionInterval: 1 },
    ultra: { reflectionSize: 1024, reflectionWalk: true, reflectionInterval: 1 },
  },
  scenery: {
    low: { detailRange: 0.6, treeRange: 0.4, woodland: 0.45, streetRange: 260, peopleNear: 7, peopleRange: 115, peopleDetailRange: 22 },
    medium: { detailRange: 0.8, treeRange: 0.65, woodland: 0.7, streetRange: 320, peopleNear: 12, peopleRange: 118, peopleDetailRange: 23 },
    high: { detailRange: 1, treeRange: 1.3, woodland: 1, streetRange: 400, peopleNear: 24, peopleRange: 120, peopleDetailRange: 25 },
    ultra: { detailRange: 1.5, treeRange: 1.5, woodland: 1.6, streetRange: 600, peopleNear: 40, peopleRange: 150, peopleDetailRange: 40 },
  },
  crowds: {
    low: { traffic: 11, people: 25 },
    medium: { traffic: 15, people: 40 },
    high: { traffic: 19, people: 60 },
  },
  effects: { low: { effects: false }, high: { effects: true } },
} as const satisfies Record<string, Partial<Record<Level, Partial<Quality>>>>;

export type Group = keyof typeof GROUPS;
/** Fails to compile, naming it, if something in Quality isn't in any group. */
type Missing = Exclude<keyof Quality, { [G in Group]: keyof (typeof GROUPS)[G]['low'] }[Group]>;
const complete: [Missing] extends [never] ? true : Missing = true;
void complete;

export const GROUP_NAMES = Object.keys(GROUPS) as Group[];
export type Levels = Readonly<Record<Group, Level>>;

/** The levels that a group comes in. */
export function levelsOf(group: Group): Level[] {
  return LEVELS.filter((level) => Object.hasOwn(GROUPS[group], level));
}

/** Every group at one level, or at the nearest below it that the group has. */
export function preset(level: Level): Levels {
  const nearest = (group: Group) => levelsOf(group).findLast((l) => LEVELS.indexOf(l) <= LEVELS.indexOf(level)) ?? 'low';
  return Object.fromEntries(GROUP_NAMES.map((group) => [group, nearest(group)])) as Record<Group, Level>;
}

export function qualityAt(levels: Levels): Quality {
  const parts = GROUP_NAMES.map((group) => {
    const part = (GROUPS[group] as Partial<Record<Level, Partial<Quality>>>)[levels[group]];
    if (!part) throw new Error(`There's no "${levels[group]}" level of ${group}`);
    return part;
  });
  // `complete` checks that between them the groups set everything.
  return Object.assign({}, ...parts) as Quality;
}

export const isTouch = matchMedia('(pointer: coarse)').matches;

/** Lowers the resolution in steps while frames are arriving too slowly. */
export class AdaptiveResolution {
  private total = 0;
  private frames = 0;
  private skip = 60;

  constructor(private ratio: number, private readonly apply: (ratio: number) => void) {}

  /** Start again from a resolution that the player chose. */
  restart(ratio: number): void {
    this.ratio = ratio;
    this.total = this.frames = 0;
    this.skip = 60;
  }

  frame(dt: number): void {
    // Shaders compile over the first frames, and after each change.
    if (this.skip > 0) {
      this.skip--;
      return;
    }
    this.total += dt;
    if (++this.frames < 90) return;
    const mean = this.total / this.frames;
    this.total = this.frames = 0;
    if (mean < 1 / 48 || this.ratio <= 0.6) return;
    this.ratio = Math.max(0.6, this.ratio * 0.82);
    this.skip = 30;
    this.apply(this.ratio);
  }
}
