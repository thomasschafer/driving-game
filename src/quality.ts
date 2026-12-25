/** What to draw, by how powerful the device is likely to be. */
export interface Quality {
  readonly carModel: string;
  readonly pixelRatio: number;
  readonly smallTextures: boolean;
  readonly anisotropy: number;
  readonly shadowSize: number;
  readonly shadowCascades: number;
  readonly shadowDistance: number;
  readonly reflectionSize: number;
  /** How many times the end of each ray that the car reflects is corrected. */
  readonly reflectionSteps: number;
  /** Frames between redrawing faces of the reflection. */
  readonly reflectionInterval: number;
  /** Multiplies how far away small details are drawn. */
  readonly detailRange: number;
  /** The same for detailed trees, which cost the most. */
  readonly treeRange: number;
  /** The share of distant trees that are drawn. */
  readonly woodland: number;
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

const HIGH: Quality = {
  carModel: 'ex90.glb', pixelRatio: 1.5, smallTextures: false, anisotropy: 8, shadowSize: 2048, shadowCascades: 3, shadowDistance: 170,
  reflectionSize: 512, reflectionSteps: 4, reflectionInterval: 1, detailRange: 1, treeRange: 1, woodland: 1, effects: true, traffic: 19,
  people: 60, peopleNear: 24, peopleRange: 120, peopleDetailRange: 25,
};

const LOW: Quality = {
  carModel: 'ex90-lite.glb', pixelRatio: 1.5, smallTextures: true, anisotropy: 4, shadowSize: 1024, shadowCascades: 2, shadowDistance: 80,
  reflectionSize: 256, reflectionSteps: 2, reflectionInterval: 2, detailRange: 0.6, treeRange: 0.4, woodland: 0.45, effects: false, traffic: 11,
  people: 25, peopleNear: 7, peopleRange: 115, peopleDetailRange: 22,
};

export const isTouch = matchMedia('(pointer: coarse)').matches;

/** ?quality=high or ?quality=low overrides the guess. */
export function chooseQuality(params: URLSearchParams): Quality {
  const asked = params.get('quality');
  if (asked !== null && asked !== 'high' && asked !== 'low') throw new Error(`Bad ?quality= value: ${asked}`);
  return (asked ?? (isTouch ? 'low' : 'high')) === 'low' ? LOW : HIGH;
}

/** Lowers the resolution in steps while frames are arriving too slowly. */
export class AdaptiveResolution {
  private total = 0;
  private frames = 0;
  private skip = 60;

  constructor(private ratio: number, private readonly apply: (ratio: number) => void) {}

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
    if (mean < 1 / 42 || this.ratio <= 0.6) return;
    this.ratio = Math.max(0.6, this.ratio * 0.82);
    this.skip = 30;
    this.apply(this.ratio);
  }
}
