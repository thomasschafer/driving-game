import type { Box, MovingObstacle } from '../car/obstacle';
import { type Crossing, type Path, type Point, type Turn, wrap } from './roads';

export type VehicleKind = 'car' | 'van' | 'bus';

/** A type of vehicle, measured from its rear axle, in metres. */
export interface CarShape {
  readonly name: string;
  readonly kind?: VehicleKind;
  readonly front: number;
  readonly back: number;
  readonly half: number;
  readonly wheelbase: number;
  readonly mass: number;
}

/** Compact UK single-decker town midi-bus (Optare Solo M710 proportions), driven on bus-safe main roads. */
export const BUS_SHAPE: CarShape = {
  name: 'bus',
  kind: 'bus',
  front: 5.1,
  back: 1.9,
  half: 1.08,
  wheelbase: 4.1,
  mass: 7200,
};

/** A sideways move away from the lane: a quintic in the share of the way from `from` to `to`, both on the car's own odometer. */
interface Shift {
  readonly from: number;
  readonly to: number;
  readonly c: readonly [number, number, number, number, number, number];
}

/** From `offset` metres left of the lane, moving left by `slope` a metre, to a steady `to`. */
export function shift(from: number, length: number, offset: number, slope: number, to: number): Shift {
  const [d, v] = [to - offset, slope * length];
  return { from, to: from + length, c: [offset, v, 0, 10 * d - 6 * v, -15 * d + 8 * v, 6 * d - 3 * v] };
}

export type Mode =
  | { readonly kind: 'driving' }
  /** Backing up to an odometer reading, perhaps to have room for a move round something. */
  | { readonly kind: 'reversing'; readonly until: number; readonly then?: () => TrafficCar['shifts'] | undefined }
  /** Knocked off its line by a collision. */
  | { readonly kind: 'struck'; still: number }
  /** Too far off its line to carry on, so it stays put with its hazard lights on. */
  | { readonly kind: 'stranded' };

export type Signal = 'none' | 'left' | 'right' | 'hazards';

/** Where one of the car's crossings is, by how much further its rear axle has to go to reach and to leave it. */
export interface Ahead {
  readonly crossing: Crossing;
  readonly from: number;
  readonly to: number;
}

const GRIP = 6.5;

export class TrafficCar implements MovingObstacle {
  /** Paths being followed, starting with any that it could still back into. */
  readonly route: Path[] = [];
  leg = 0;
  /** Distance of the rear axle along the current path. */
  s: number;
  /** Speed along the road, negative in reverse, and the acceleration, m/s and m/s². */
  v: number;
  a = 0;
  /** Counts up going forwards and down in reverse. */
  odometer = 0;
  shifts: Shift[] = [];
  mode: Mode = { kind: 'driving' };
  readonly held = new Set<Crossing>();
  ahead: Ahead[] = [];
  /** How far it can go before a crossing that isn't its turn yet. */
  free = Infinity;
  /** What kept it out of the crossing it last asked for: somebody in one of these zones, or a full road beyond. */
  barred: number | 'full' | undefined;
  /** How far it could get if whatever is stopped now stays stopped. */
  reach = Infinity;
  /** Seconds since it last moved properly. */
  waiting = 0;
  /** Seconds spent out of the player's sight. */
  unseen = 0;
  /** Seconds left before considering another way round something. */
  patience = 0;
  braking = false;
  signal: Signal = 'none';

  /** The middle of the rear axle, and the direction the car points. */
  readonly axle: Point = { x: 0, y: 0, angle: 0, bend: 0 };
  x = 0;
  y = 0;
  heading = 0;
  readonly halfLength: number;
  readonly halfWidth: number;
  /** Movement once it's been knocked off its line. */
  private loose = { vx: 0, vy: 0, spin: 0 };
  /** Against something that it can't be pushed through. */
  wedged = false;

  constructor(readonly id: number, readonly shape: CarShape, start: Path, s: number, /** How this driver's speed compares with others'. */ readonly temper: number) {
    this.route.push(start);
    this.s = s;
    this.v = start.speed(s) * temper;
    this.halfLength = (shape.front + shape.back) / 2;
    this.halfWidth = shape.half;
    this.settle();
  }

  get isBus(): boolean {
    return this.shape.kind === 'bus';
  }

  get path(): Path {
    return this.route[this.leg]!;
  }

  /** Whether it's following a lane, rather than sitting where a collision left it. */
  get onRoute(): boolean {
    return this.mode.kind === 'driving' || this.mode.kind === 'reversing';
  }

  /** Whether others need to look where it is, because its place along its path doesn't say. */
  get astray(): boolean {
    return this.shifts.length > 0 || this.mode.kind !== 'driving';
  }

  get mass(): number {
    return this.wedged ? Infinity : this.shape.mass;
  }

  get inertia(): number {
    return (this.mass * (this.halfLength ** 2 + this.halfWidth ** 2)) / 3;
  }

  get vx(): number {
    return this.onRoute ? this.v * Math.cos(this.heading) : this.loose.vx;
  }

  get vy(): number {
    return this.onRoute ? this.v * Math.sin(this.heading) : this.loose.vy;
  }

  get spin(): number {
    return this.onRoute ? this.v * this.axle.bend : this.loose.spin;
  }

  hit(ix: number, iy: number, x: number, y: number): void {
    if (this.onRoute) {
      this.loose = { vx: this.vx, vy: this.vy, spin: this.spin };
      this.v = this.a = 0;
    }
    this.mode = { kind: 'struck', still: 0 };
    this.loose.vx += ix / this.mass;
    this.loose.vy += iy / this.mass;
    this.loose.spin += ((x - this.x) * iy - (y - this.y) * ix) / this.inertia;
  }

  /** Slides on locked wheels until friction stops it. */
  slide(dt: number): void {
    const { loose } = this;
    const speed = Math.hypot(loose.vx, loose.vy);
    const keep = Math.max(0, 1 - (GRIP * dt) / Math.max(speed, 1e-6));
    loose.vx *= keep;
    loose.vy *= keep;
    loose.spin = Math.sign(loose.spin) * Math.max(0, Math.abs(loose.spin) - (GRIP / this.halfLength) * dt);
    this.x += loose.vx * dt;
    this.y += loose.vy * dt;
    this.heading += loose.spin * dt;
    this.fromMiddle();
  }

  get slipping(): boolean {
    return !this.onRoute && Math.hypot(this.loose.vx, this.loose.vy) + Math.abs(this.loose.spin) > 0.02;
  }

  stopAt(place: { x: number; y: number; heading: number }): void {
    this.loose = { vx: 0, vy: 0, spin: 0 };
    Object.assign(this, { x: place.x, y: place.y, heading: place.heading });
    this.fromMiddle();
  }

  private fromMiddle(): void {
    const ahead = (this.shape.front - this.shape.back) / 2;
    this.axle.x = this.x - ahead * Math.cos(this.heading);
    this.axle.y = this.y - ahead * Math.sin(this.heading);
    this.axle.angle = this.heading;
    this.axle.bend = 0;
  }

  /** Moves along the route, then places the car there. */
  travel(distance: number): void {
    const [offset, slope] = this.sideways(this.odometer);
    const bend = this.path.at(this.s, this.axle).bend;
    const along = distance / Math.hypot(1 - bend * offset, slope);
    this.odometer += along;
    this.s += along;
    while (this.s > this.path.length && this.leg < this.route.length - 1) {
      this.s -= this.path.length;
      this.leg++;
    }
    while (this.s < 0 && this.leg > 0) {
      this.leg--;
      this.s += this.path.length;
    }
    this.s = Math.max(0, Math.min(this.s, this.path.length));
    // Two back is as much as anyone reverses.
    while (this.leg > 2) {
      this.route.shift();
      this.leg--;
    }
    if (this.shifts.length && this.odometer > this.shifts.at(-1)!.to && this.v >= 0) this.shifts = [];
    this.settle();
  }

  /** Works out the car's place from its route. */
  settle(): void {
    this.poseAt(0, this.axle);
    this.heading = this.axle.angle;
    const ahead = (this.shape.front - this.shape.back) / 2;
    this.x = this.axle.x + ahead * Math.cos(this.heading);
    this.y = this.axle.y + ahead * Math.sin(this.heading);
  }

  /** Offset to the left of the lane at an odometer reading, with its first and second derivatives. */
  sideways(odometer: number, shifts = this.shifts): [number, number, number] {
    if (!shifts.length || odometer >= shifts.at(-1)!.to) return [0, 0, 0];
    const now = shifts.find((p) => odometer < p.to)!;
    const length = now.to - now.from;
    const u = Math.max(0, (odometer - now.from) / length);
    const [a, b, , d, e, f] = now.c;
    // Before the first shift began, backing up from it, the car keeps straight.
    return [a + b * u + d * u ** 3 + e * u ** 4 + f * u ** 5, (b + 3 * d * u ** 2 + 4 * e * u ** 3 + 5 * f * u ** 4) / length, (6 * d * u + 12 * e * u ** 2 + 20 * f * u ** 3) / length ** 2];
  }

  /** Where the rear axle will be `distance` further on, or back if that's negative. */
  poseAt(distance: number, out: Point, shifts = this.shifts): Point {
    let [leg, s] = [this.leg, this.s + distance];
    while (s > this.route[leg]!.length && leg < this.route.length - 1) s -= this.route[leg++]!.length;
    while (s < 0 && leg > 0) s += this.route[--leg]!.length;
    this.route[leg]!.at(s, out);
    if (!shifts.length) return out;
    const [offset, slope, curl] = this.sideways(this.odometer + distance, shifts);
    const across = 1 - out.bend * offset;
    out.x -= offset * Math.sin(out.angle);
    out.y += offset * Math.cos(out.angle);
    out.angle += Math.atan2(slope, across);
    out.bend = out.bend / across + curl;
    return out;
  }

  /** The car's outline when its rear axle is somewhere else. */
  boxAt(axle: Point): Box {
    const ahead = (this.shape.front - this.shape.back) / 2;
    return { x: axle.x + ahead * Math.cos(axle.angle), y: axle.y + ahead * Math.sin(axle.angle), heading: axle.angle, halfLength: this.halfLength, halfWidth: this.halfWidth };
  }

  /** Goes back to its lane from wherever it was left, if that's close enough to steer back smoothly. */
  rejoin(): boolean {
    const near = { d: Infinity, along: 0 };
    const p: Point = { x: 0, y: 0, angle: 0, bend: 0 };
    for (let along = -4; along <= 6; along += 0.25) {
      if (this.s + along < 0 && this.leg === 0) continue;
      const { x, y } = this.poseAt(along, p, []);
      const d = Math.hypot(x - this.axle.x, y - this.axle.y);
      if (d < near.d) Object.assign(near, { d, along });
    }
    const { x, y, angle } = this.poseAt(near.along, p, []);
    const offset = (this.axle.y - y) * Math.cos(angle) - (this.axle.x - x) * Math.sin(angle);
    const turned = wrap(this.axle.angle - angle);
    if (Math.abs(offset) > 1.4 || Math.abs(turned) > 0.3) return false;
    this.s += near.along;
    while (this.s < 0 && this.leg > 0) this.s += this.route[--this.leg]!.length;
    while (this.s > this.path.length && this.leg < this.route.length - 1) this.s -= this.route[this.leg++]!.length;
    this.s = Math.max(0, Math.min(this.s, this.path.length));
    this.odometer += near.along;
    this.shifts = [shift(this.odometer, 10 + 4 * Math.abs(offset), offset, Math.tan(turned), 0)];
    this.mode = { kind: 'driving' };
    this.v = this.a = 0;
    this.settle();
    return true;
  }

  /** The next turn, and how far off it is; negative once in it. */
  nextTurn(): { turn: Turn; from: number; to: number } | undefined {
    let from = -this.s;
    for (let leg = this.leg; leg < this.route.length; leg++) {
      const path = this.route[leg]!;
      if (path.kind === 'turn') return { turn: path.turn, from, to: from + path.length };
      from += path.length;
    }
    return undefined;
  }
}
