/** Physical description of a car. Lengths in metres, masses in kilograms, forces in newtons, angles in radians. */
export interface CarSpec {
  readonly name: string;
  readonly mass: number;
  /** Yaw, pitch and roll moments of inertia, kg m². */
  readonly inertia: { readonly yaw: number; readonly pitch: number; readonly roll: number };
  readonly length: number;
  readonly width: number;
  readonly wheelbase: number;
  /** Distance from the centre of mass to the front axle. */
  readonly cgToFront: number;
  readonly cgHeight: number;
  readonly track: number;
  readonly wheelRadius: number;
  readonly maxSteer: number;
  /** Total motor force at the wheels, and the power above which it is power-limited. */
  readonly driveForce: number;
  readonly drivePower: number;
  readonly frontDriveShare: number;
  readonly brakeForce: number;
  readonly frontBrakeShare: number;
  /** One-pedal deceleration when lifting off, m/s². */
  readonly regen: number;
  readonly topSpeed: number;
  readonly dragArea: number;
  readonly rollingResistance: number;
  readonly tyre: { readonly grip: number; readonly stiffness: number; readonly shape: number };
  /**
   * Per-wheel spring rate (N/m), damping (N s/m), per-axle anti-roll stiffness (N/m), the share of pitching that the
   * suspension geometry resists, and how far a wheel can hang below its place at rest (m).
   */
  readonly suspension: { readonly spring: number; readonly damper: number; readonly antiRoll: number; readonly antiDive: number; readonly droop: number };
}

export const EX90: CarSpec = {
  name: 'Volvo EX90',
  mass: 2780,
  inertia: { yaw: 5400, pitch: 5200, roll: 1150 },
  length: 5.037,
  width: 1.964,
  wheelbase: 2.985,
  cgToFront: 1.5,
  cgHeight: 0.6,
  track: 1.675,
  wheelRadius: 0.382,
  maxSteer: 0.61,
  driveForce: 15500,
  drivePower: 300_000,
  frontDriveShare: 0.4,
  brakeForce: 29000,
  frontBrakeShare: 0.62,
  regen: 1.3,
  topSpeed: 50,
  dragArea: 0.29 * 2.75,
  rollingResistance: 0.011,
  tyre: { grip: 1.02, stiffness: 11, shape: 1.45 },
  suspension: { spring: 42_000, damper: 5200, antiRoll: 78_000, antiDive: 0.5, droop: 0.1 },
};
