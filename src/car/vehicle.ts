import type { Ground } from '../world/ground';
import type { MovingObstacle } from './obstacle';
import type { CarSpec } from './spec';

const G = 9.81;
const STEP = 1 / 240;
const WHEELS = [
  { front: true, side: 1 },
  { front: true, side: -1 },
  { front: false, side: 1 },
  { front: false, side: -1 },
] as const;

export interface Controls {
  /** 0 to 1. */
  throttle: number;
  brake: number;
  /** -1 (right) to 1 (left). */
  steer: number;
  handbrake: boolean;
}

export interface WheelState {
  /** Suspension travel from rest, positive in compression. It stops at the suspension's droop, where the wheel leaves the ground. */
  travel: number;
  velocity: number;
  load: number;
  spin: number;
  slip: number;
}

/**
 * A car as a planar rigid body with per-axle tyre forces, on top of a sprung body that heaves, pitches and rolls.
 * World axes are x east, y north, z up. Heading is anticlockwise from east.
 */
export class Vehicle {
  x: number;
  y: number;
  heading: number;
  /** Velocity in the car's frame: forward and left. */
  forward = 0;
  lateral = 0;
  yawRate = 0;
  /** Body height above sea level at the centre of mass's ground projection, with pitch (nose up) and roll (left side up). */
  z: number;
  pitch = 0;
  roll = 0;
  steerAngle = 0;
  reversing = false;
  /** Longitudinal acceleration felt by the body, m/s². */
  accel = 0;
  /** Set to the speed of the last impact, for sound. */
  impact = 0;
  /** Whether it is driving on setts. */
  cobbled = false;
  /** Other cars near enough to run into. */
  obstacles: readonly MovingObstacle[] = [];
  readonly wheels: WheelState[] = WHEELS.map(() => ({ travel: 0, velocity: 0, load: 0, spin: 0, slip: 0 }));

  private vz = 0;
  private pitchRate = 0;
  private rollRate = 0;
  private remainder = 0;

  constructor(readonly spec: CarSpec, private readonly ground: Ground, start: { x: number; y: number; heading: number }) {
    this.x = start.x;
    this.y = start.y;
    this.heading = start.heading;
    this.z = ground.height(start.x, start.y);
    this.settle();
  }

  get speed(): number {
    return Math.hypot(this.forward, this.lateral);
  }

  update(dt: number, controls: Controls): void {
    this.cobbled = this.ground.cobbled(this.x, this.y);
    this.remainder = Math.min(this.remainder + dt, 0.1);
    while (this.remainder >= STEP) {
      this.step(controls);
      this.remainder -= STEP;
    }
  }

  /** World position of a wheel's contact point. */
  wheelPosition(index: number): { x: number; y: number } {
    const { front, side } = WHEELS[index]!;
    const along = front ? this.spec.cgToFront : this.spec.cgToFront - this.spec.wheelbase;
    const across = (side * this.spec.track) / 2;
    const cos = Math.cos(this.heading);
    const sin = Math.sin(this.heading);
    return { x: this.x + along * cos - across * sin, y: this.y + along * sin + across * cos };
  }

  private settle(): void {
    for (let i = 0; i < 960; i++) this.stepBody(0, 0);
  }

  private step(c: Controls): void {
    const s = this.spec;
    this.steer(c.steer);

    const wantsReverse = c.brake > 0 && c.throttle === 0 && this.forward < 0.3;
    if (wantsReverse) this.reversing = true;
    else if (c.throttle > 0) this.reversing = false;

    let drive = 0;
    let brake = 0;
    if (this.reversing) {
      drive = -0.35 * s.driveForce * c.brake * Math.max(0, 1 + this.forward / 6);
    } else {
      const available = Math.min(s.driveForce, s.drivePower / Math.max(this.forward, 1));
      drive = available * c.throttle * Math.max(0, Math.min(1, (s.topSpeed - this.forward) / 2));
      brake = c.brake * s.brakeForce;
      if (c.throttle === 0) brake += s.regen * s.mass * Math.min(1, Math.abs(this.forward) / 3);
    }
    if (this.reversing && c.brake === 0) brake += s.regen * s.mass;

    const [fl, fr, rl, rr] = this.wheels as [WheelState, WheelState, WheelState, WheelState];
    const loadFront = fl.load + fr.load;
    const loadRear = rl.load + rr.load;
    const rearShare = 1 - s.frontBrakeShare;
    const direction = Math.tanh(this.forward * 4);
    const longFront = drive * s.frontDriveShare - direction * brake * s.frontBrakeShare;
    const handbrake = c.handbrake ? 0.75 * s.tyre.grip * loadRear : 0;
    const longRear = drive * (1 - s.frontDriveShare) - direction * (brake * rearShare + handbrake);

    const front = this.axle(longFront, loadFront, this.lateral + s.cgToFront * this.yawRate, this.steerAngle);
    const cgToRear = s.wheelbase - s.cgToFront;
    const rear = this.axle(longRear, loadRear, this.lateral - cgToRear * this.yawRate, 0);
    fl.slip = fr.slip = front.slip;
    rl.slip = rr.slip = rear.slip;

    const cos = Math.cos(this.steerAngle);
    const sin = Math.sin(this.steerAngle);
    const drag = 0.5 * 1.225 * s.dragArea * this.forward * Math.abs(this.forward);
    const rolling = s.rollingResistance * s.mass * G * direction;
    const slope = this.slope();
    const fx = front.long * cos - front.side * sin + rear.long - drag - rolling;
    const fy = front.long * sin + front.side * cos + rear.side;
    const torque = s.cgToFront * (front.long * sin + front.side * cos) - cgToRear * rear.side;

    // A slope only pulls the car along it through the wheels that are on it.
    const grounded = this.wheels.filter((w) => w.load > 0).length / this.wheels.length;
    const ax = fx / s.mass - G * slope.along * grounded;
    const ay = fy / s.mass - G * slope.across * grounded;
    this.forward += (ax + this.lateral * this.yawRate) * STEP;
    this.lateral += (ay - this.forward * this.yawRate) * STEP;
    this.yawRate += (torque / s.inertia.yaw) * STEP;

    // Slip angles are meaningless near standstill, so blend towards pure rolling there.
    const crawl = Math.max(0, 1 - Math.abs(this.forward) / 2.5);
    if (crawl > 0) {
      const rollingYaw = (this.forward * Math.tan(this.steerAngle)) / s.wheelbase;
      const k = Math.min(1, crawl * 30 * STEP);
      this.yawRate += (rollingYaw - this.yawRate) * k;
      this.lateral += (rollingYaw * cgToRear - this.lateral) * k;
    }
    const idle = c.throttle === 0 && !(this.reversing && c.brake > 0);
    if (idle && Math.abs(this.forward) < 0.08) this.forward = this.lateral = this.yawRate = 0;

    this.heading += this.yawRate * STEP;
    const ch = Math.cos(this.heading);
    const sh = Math.sin(this.heading);
    this.x += (this.forward * ch - this.lateral * sh) * STEP;
    this.y += (this.forward * sh + this.lateral * ch) * STEP;

    this.accel = fx / s.mass;
    this.stepBody(this.accel, fy / s.mass);
    this.collide();
    for (const w of this.wheels) w.spin += (this.forward / s.wheelRadius) * STEP;
  }

  private steer(input: number): void {
    // Hold steering to what the tyres can use at speed, as a driver would, and limit how fast the wheel turns.
    const v = Math.max(Math.abs(this.forward), 0.1);
    const useful = Math.atan((this.spec.wheelbase * 0.95 * this.spec.tyre.grip * G) / (v * v)) + 0.05;
    const target = input * Math.min(this.spec.maxSteer, useful);
    const rate = (input === 0 ? 1.6 : 1.0) * STEP;
    this.steerAngle += Math.min(rate, Math.max(-rate, target - this.steerAngle));
  }

  /** Combined-slip tyre force for one axle, in the wheel's frame but with the lateral part measured along the car. */
  private axle(long: number, load: number, side: number, steer: number): { long: number; side: number; slip: number } {
    const { grip, stiffness, shape } = this.spec.tyre;
    const limit = grip * load;
    // Below the reference speed both terms shrink together, so a wheel rolling where it points never reads as slipping.
    const reference = Math.max(Math.abs(this.forward), 0.3);
    const angle = Math.atan2(side, reference) - Math.atan((Math.tan(steer) * this.forward) / reference);
    const used = Math.max(-limit, Math.min(limit, long));
    const left = Math.sqrt(Math.max(0, limit * limit - used * used * 0.94));
    const fade = Math.min(1, this.speed / 1.5);
    const lateral = -left * Math.sin(shape * Math.atan(stiffness * angle)) * fade;
    const slip = Math.max(Math.abs(long) / Math.max(limit, 1) - 0.9, Math.abs(angle) * fade - 0.12, 0);
    return { long: used, side: lateral, slip };
  }

  private slope(): { along: number; across: number } {
    const c = Math.cos(this.heading);
    const s = Math.sin(this.heading);
    const h = (a: number, b: number) => this.ground.height(this.x + a * c - b * s, this.y + a * s + b * c);
    return { along: (h(1.5, 0) - h(-1.5, 0)) / 3, across: (h(0, 0.85) - h(0, -0.85)) / 1.7 };
  }

  /** Heave, pitch and roll of the sprung body on four spring-damper corners. */
  private stepBody(ax: number, ay: number): void {
    const s = this.spec;
    const rest = (front: boolean) => (s.mass * G * (front ? s.wheelbase - s.cgToFront : s.cgToFront)) / s.wheelbase / 2;
    const corner = WHEELS.map(({ front, side }, i) => {
      const along = front ? s.cgToFront : s.cgToFront - s.wheelbase;
      const across = (side * s.track) / 2;
      const p = this.wheelPosition(i);
      const travel = this.ground.height(p.x, p.y) + unevenness(p.x, p.y, this.cobbled) - (this.z + along * this.pitch + across * this.roll);
      return { front, along, across, travel: Math.max(travel, -s.suspension.droop) };
    });
    const { droop } = s.suspension;
    // A wheel at the end of its travel hangs in the air and carries nothing.
    const hanging = corner.map((c) => c.travel <= -droop);
    let force = -s.mass * G;
    let pitching = s.cgHeight * (1 - s.suspension.antiDive) * s.mass * ax;
    let rolling = s.cgHeight * s.mass * ay;
    corner.forEach((c, i) => {
      const wheel = this.wheels[i]!;
      const opposite = corner[i ^ 1]!;
      const velocity = Math.max(-3, Math.min(3, (c.travel - wheel.travel) / STEP));
      wheel.velocity += (velocity - wheel.velocity) * 0.25;
      wheel.travel = c.travel;
      const bump = c.travel > 0.09 ? (c.travel - 0.09) * 250_000 : 0;
      wheel.load = hanging[i] ? 0 : Math.max(0, rest(c.front) + s.suspension.spring * c.travel + s.suspension.damper * wheel.velocity
        + s.suspension.antiRoll * (c.travel - opposite.travel) * 0.5 + bump);
      force += wheel.load;
      pitching += wheel.load * c.along;
      rolling += wheel.load * c.across;
    });
    this.vz += (force / s.mass) * STEP;
    this.pitchRate += (pitching / s.inertia.pitch) * STEP;
    this.rollRate += (rolling / s.inertia.roll) * STEP;
    this.z += this.vz * STEP;
    this.pitch += this.pitchRate * STEP;
    this.roll += this.rollRate * STEP;
  }

  /** Push the car's rounded outline out of walls and other cars, sharing out the momentum. */
  private collide(): void {
    const s = this.spec;
    const radius = s.width / 2;
    const reach = s.length / 2 - radius;
    const centre = s.cgToFront - s.wheelbase / 2;
    for (const along of [centre + reach, centre, centre - reach]) {
      const c = Math.cos(this.heading);
      const n = Math.sin(this.heading);
      const px = this.x + along * c;
      const py = this.y + along * n;
      for (const [x1, y1, x2, y2] of this.ground.wallsNear(px, py)) {
        const wx = x2 - x1;
        const wy = y2 - y1;
        const t = Math.max(0, Math.min(1, ((px - x1) * wx + (py - y1) * wy) / Math.max(wx * wx + wy * wy, 1e-6)));
        const dx = px - (x1 + t * wx);
        const dy = py - (y1 + t * wy);
        const distance = Math.hypot(dx, dy);
        if (distance >= radius || distance < 1e-6) continue;
        this.push(along, dx / distance, dy / distance, radius - distance);
      }
      for (const other of this.obstacles) {
        const touch = contact(other, px, py, radius);
        if (touch) this.push(along, touch.nx, touch.ny, touch.depth, other);
      }
    }
  }

  /**
   * One of the outline's circles, `along` the car, is `depth` inside something whose surface faces (nx, ny). Without an
   * `other` it's a wall.
   */
  private push(along: number, nx: number, ny: number, depth: number, other?: MovingObstacle): void {
    const s = this.spec;
    const c = Math.cos(this.heading);
    const n = Math.sin(this.heading);
    // Where they touch, and how fast the other surface is coming.
    const reach = s.width / 2 - depth;
    const [tx, ty] = [this.x + along * c - nx * reach, this.y + along * n - ny * reach];
    const [ox, oy] = other ? [tx - other.x, ty - other.y] : [0, 0];
    const coming = other ? (other.vx - other.spin * oy) * nx + (other.vy + other.spin * ox) * ny : 0;
    this.x += nx * depth;
    this.y += ny * depth;
    // Normal and lever arm in the car's frame.
    const nf = nx * c + ny * n;
    const nl = -nx * n + ny * c;
    const approach = this.forward * nf + (this.lateral + along * this.yawRate) * nl - coming;
    if (approach >= 0) return;
    const arm = along * nl;
    const lever = ox * ny - oy * nx;
    const give = other ? 1 / other.mass + (lever * lever) / other.inertia : 0;
    const impulse = (-1.12 * approach) / (1 / s.mass + (arm * arm) / s.inertia.yaw + give);
    this.forward += (impulse * nf) / s.mass;
    this.lateral += (impulse * nl) / s.mass;
    this.yawRate += (impulse * arm) / s.inertia.yaw;
    if (other) other.hit(-impulse * nx, -impulse * ny, tx, ty);
    // Walls also scrape some speed off.
    else this.forward *= Math.max(0, 1 + 0.12 * approach * STEP * 60);
    this.impact = Math.max(this.impact, -approach);
  }
}

/** The dips and ripples too small for the map, in metres, as a tyre smooths them out. Setts have settled more than tarmac. */
function unevenness(x: number, y: number, cobbled: boolean): number {
  const waves = 0.0016 * (Math.sin(x * 1.31 + y * 0.57) + Math.sin(y * 1.73 - x * 0.41 + 1.3));
  if (!cobbled) return waves;
  return waves + 0.0022 * (Math.sin(x * 4.3 + y * 2.9) + Math.sin(y * 5.1 - x * 3.1 + 0.7) + Math.sin(x * 7.7 + y * 6.1 + 2.1));
}

/** Corners of other cars are rounded this much. */
const ROUNDED = 0.3;

/** How a circle overlaps a car: the way out, and how far. */
function contact(car: MovingObstacle, x: number, y: number, radius: number): { nx: number; ny: number; depth: number } | undefined {
  const [dx, dy] = [x - car.x, y - car.y];
  const outer = Math.hypot(car.halfLength, car.halfWidth) + radius;
  if (dx * dx + dy * dy > outer * outer) return undefined;
  const [c, n] = [Math.cos(car.heading), Math.sin(car.heading)];
  const [along, across] = [dx * c + dy * n, dy * c - dx * n];
  const [length, width] = [car.halfLength - ROUNDED, car.halfWidth - ROUNDED];
  let [ex, ey] = [along - Math.max(-length, Math.min(length, along)), across - Math.max(-width, Math.min(width, across))];
  let gap = Math.hypot(ex, ey);
  let depth = radius + ROUNDED - gap;
  if (depth <= 0) return undefined;
  if (gap < 1e-6) {
    // The circle's middle is inside the car, so leave by the nearest side.
    const [endways, sideways] = [length - Math.abs(along), width - Math.abs(across)];
    [ex, ey, gap] = endways < sideways ? [Math.sign(along) || 1, 0, 1] : [0, Math.sign(across) || 1, 1];
    depth += Math.min(endways, sideways);
  }
  return { nx: (ex * c - ey * n) / gap, ny: (ex * n + ey * c) / gap, depth };
}
