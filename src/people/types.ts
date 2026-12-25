/** Data exported by tools/world/people.py into public/assets/people.json. */
export interface CharacterInfo {
  readonly name: string;
  readonly height: number;
  readonly stride: number;
  readonly nearVerts: number;
  readonly farVerts: number;
  readonly hasJacket: boolean;
  readonly hasBag: boolean;
  readonly dress: boolean;
}

export interface LodSpec {
  readonly tris: number;
  readonly maxVerts: number;
}

export interface PavementLane {
  readonly route: string;
  readonly density: number;
  readonly points: readonly (readonly [number, number])[];
}

export interface StandSpot {
  readonly x: number;
  readonly y: number;
  readonly heading: number;
  readonly kind: 'shop' | 'bus';
  readonly weight: number;
}

export interface ChatPair {
  /** [x, y, heading] for each of the two speakers. */
  readonly a: readonly [number, number, number];
  readonly b: readonly [number, number, number];
  readonly weight: number;
}

/** [x, y, trunkRadius] for trees close enough to pavements to steer round. */
export type TreeTrunk = readonly [number, number, number];

export interface PeoplePlaces {
  readonly lanes: readonly PavementLane[];
  readonly spots: readonly StandSpot[];
  readonly chats: readonly ChatPair[];
  readonly trees: readonly TreeTrunk[];
}

export interface PeopleData {
  readonly version: number;
  readonly walkFrames: number;
  readonly idleFrames: number;
  readonly totalFrames: number;
  readonly posMin: readonly [number, number, number];
  readonly posSpan: readonly [number, number, number];
  readonly near: LodSpec;
  readonly far: LodSpec;
  readonly characters: readonly CharacterInfo[];
  readonly places: PeoplePlaces;
}

/** Per-instance muted British summer clothing palette (linear RGB). */
export interface Outfit {
  readonly top: readonly [number, number, number];
  readonly bottom: readonly [number, number, number];
  readonly outer: readonly [number, number, number];
  readonly shoes: readonly [number, number, number];
  /** Subtle per-instance skin warmth/brightness variation (-0.07..+0.07). */
  readonly skinShift: number;
}

export type Activity = 'walk' | 'stand';

/** Live state of one pedestrian in world coordinates (x east, y north, z up). */
export interface Person {
  readonly id: number;
  readonly character: number;
  readonly stride: number;
  readonly outfit: Outfit;
  readonly walkSpeed: number;
  activity: Activity;
  x: number;
  y: number;
  z: number;
  /** Heading anticlockwise from east, matching Vehicle and TrafficCar. */
  heading: number;
  /** Previous frame pose for TRAA / motion-blur velocity vectors. */
  prevX: number;
  prevY: number;
  prevZ: number;
  prevHeading: number;
  /** Continuous gait phase [0, 1), advanced strictly by distanceWalked / stride. */
  walkPhase: number;
  /** Calm idle cycle phase [0, 1). */
  idlePhase: number;
  /** Smooth blend between idle (0) and walking (1). */
  walkWeight: number;
  /** True while actively stepping back from an approaching car. */
  dodging: boolean;
}
