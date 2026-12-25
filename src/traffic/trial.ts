/** Runs the traffic with a stand-in for the player, for tests. */
import { type Box, touching } from '../car/obstacle';
import { ground, read } from '../world/testing';
import { BUS_SHAPE, type CarShape, type TrafficCar } from './car';
import { type Path, type Point, type RoadData, Roads } from './roads';
import { type Player, Traffic } from './simulation';

export const rawRoadData = JSON.parse(read('traffic.json').toString()) as RoadData;
export const roads = new Roads(rawRoadData);

const VANS = new Set(['panel', 'courier']);

/** The car and van sizes recorded in the built models. */
export const carShapes: readonly CarShape[] = (() => {
  const file = read('parked.glb');
  const { nodes } = JSON.parse(file.toString('utf8', 20, 20 + file.readUInt32LE(12))) as { nodes: { name: string; extras?: { length?: number; width: number; rear: number; base: number } }[] };
  return nodes.flatMap(({ name, extras: e }) => (e?.length && name !== 'bus' ? [{ name, kind: VANS.has(name) ? ('van' as const) : ('car' as const), front: e.length / 2 - e.rear, back: e.length / 2 + e.rear, half: e.width / 2, wheelbase: e.base, mass: 1400 }] : []));
})();

/** Every traffic vehicle shape, including cars, vans and the single-decker town bus. */
export const shapes: readonly CarShape[] = [...carShapes, BUS_SHAPE];

/** Nearest road path to a world coordinate, for placing test drivers without fragile numeric path IDs. */
export function roadNear(x: number, y: number): Path {
  const p: Point = { x: 0, y: 0, angle: 0, bend: 0 };
  let best: { path: Path; d: number } | undefined;
  for (const path of roads.pathsNear(x, y, 80)) {
    if (path.kind !== 'road' || path.leadsOff !== undefined) continue;
    for (let s = 0; s <= path.length; s += 4) {
      path.at(s, p);
      const d = Math.hypot(p.x - x, p.y - y);
      if (!best || d < best.d) best = { path, d };
    }
  }
  if (!best) throw new Error(`No road found near (${x}, ${y})`);
  return best.path;
}

/** Repeatable random numbers. */
export function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Somebody driving the player's car along the lanes, one way or the other, who stops for cars in front and now and then for no reason. */
export class Stand implements Player {
  x = 0;
  y = 0;
  heading = 0;
  vx = 0;
  vy = 0;
  readonly halfLength = 2.52;
  readonly halfWidth = 0.98;
  speed = 0;
  /** Seconds left to stay put. */
  resting = 0;
  /** Seconds since something first blocked the way. */
  blocked = 0;
  private path: Path;
  private s: number;
  private readonly point: Point = { x: 0, y: 0, angle: 0, bend: 0 };

  constructor(private readonly random: () => number, start: number, private backwards: boolean, private readonly rests: boolean, private readonly top: number) {
    this.path = roads.path(start);
    this.s = this.path.length / 2;
    this.place();
  }

  private boxAt(ahead: number): Box {
    const sign = this.backwards ? -1 : 1;
    let [path, s] = [this.path, this.s + ahead * sign];
    if (s > path.length && path.then.length) [path, s] = [roads.path(path.then[0]!), s - path.length];
    const { x, y, angle } = path.at(s, this.point);
    const heading = angle + (this.backwards ? Math.PI : 0);
    return { x: x + 1.45 * Math.cos(heading), y: y + 1.45 * Math.sin(heading), heading, halfLength: this.halfLength, halfWidth: this.halfWidth };
  }

  private place(): void {
    const { x, y, heading } = this.boxAt(0);
    Object.assign(this, { x, y, heading, vx: this.speed * Math.cos(heading), vy: this.speed * Math.sin(heading) });
  }

  update(dt: number, cars: readonly TrafficCar[]): void {
    const near = cars.filter((c) => Math.hypot(c.x - this.x, c.y - this.y) < 40);
    let clear = Infinity;
    for (let d = 0.5; d < 4 + (this.speed * this.speed) / 6 && clear === Infinity; d += 1) {
      const box = this.boxAt(d);
      if (near.some((c) => touching(box, c, 0.2, 0.8))) clear = d;
    }
    this.blocked = clear < Infinity ? this.blocked + dt : 0;
    if (this.blocked > 45) {
      // Give up and go the other way, turning on the spot: the axle that leads is then the other one.
      const s = this.s + (this.backwards ? -2.9 : 2.9);
      if (s > 0 && s < this.path.length) {
        this.s = s;
        this.backwards = !this.backwards;
        this.blocked = 0;
      }
    }
    if (this.rests && this.resting <= 0 && this.random() < dt / 45) this.resting = 8 + this.random() * 40;
    this.resting -= dt;
    const wanted = clear < Infinity || this.resting > 0 ? 0 : Math.min(this.top, this.path.speed(this.s) * 1.2);
    this.speed += Math.max(-6 * dt, Math.min(2.5 * dt, wanted - this.speed));
    this.s += this.speed * dt * (this.backwards ? -1 : 1);
    if (this.s > this.path.length || this.s < 0) {
      const next = this.backwards ? this.path.from : this.path.then;
      const left = this.backwards ? -this.s : this.s - this.path.length;
      // The map's edges are left alone where possible, as there's little to see there.
      const inside = next.filter((id) => (this.backwards ? [id, ...roads.path(id).from].every((from) => roads.path(from).from.length) : roads.path(id).leadsOff === undefined));
      const options = inside.length ? inside : next;
      if (options.length) {
        this.path = roads.path(options[Math.floor(this.random() * options.length)]!);
        this.s = this.backwards ? this.path.length - left : left;
      } else {
        this.backwards = !this.backwards;
        this.s = Math.max(0, Math.min(this.s, this.path.length));
      }
    }
    this.place();
  }
}

export interface Findings {
  /** Pairs of cars that overlapped, by when and where. */
  readonly overlaps: string[];
  /** Times that a car touched the player without the player having driven into it. */
  readonly rammed: string[];
  readonly offRoad: string[];
  hardest: number;
  quickest: number;
  /** The biggest change of direction or place from one frame to the next that the car's speed doesn't explain. */
  jump: number;
  longest: number;
  near: number;
  moving: number;
  detours: number;
  reversals: number;
  appeared: string[];
  removed: Traffic['removed'];
}

/** Somebody watching from the roadside. */
export class Bystander implements Player {
  readonly heading = 0;
  readonly vx = 0;
  readonly vy = 0;
  readonly speed = 0;
  readonly halfLength = 2.52;
  readonly halfWidth = 0.98;
  constructor(readonly x: number, readonly y: number) {}
  update(): void {}
}

export function trial(seed: number, seconds: number, player: Stand | Bystander, count = 22, each?: (time: number, traffic: Traffic) => void): Findings {
  const traffic = new Traffic(roads, ground, { count, shapes, random: seeded(seed) }, player);
  const found: Findings = { overlaps: [], rammed: [], offRoad: [], hardest: 0, quickest: 0, jump: 0, longest: 0, near: 0, moving: 0, detours: 0, reversals: 0, appeared: [], removed: traffic.removed };
  const dt = 1 / 30;
  const before = new Map<TrafficCar, { x: number; y: number; heading: number; v: number; kind: string; shifts: number; seen: boolean }>();
  const touchingNow = new Set<string>();
  let frames = 0;
  for (let time = 0; time < seconds; time += dt, frames++) {
    player.update(dt, traffic.cars);
    const camera = { x: player.x - 8 * Math.cos(player.heading), y: player.y - 8 * Math.sin(player.heading) };
    traffic.update(dt, player, camera);
    each?.(time, traffic);
    const { cars } = traffic;
    const see = frames % 10 === 0 ? roads.viewFrom(camera.x, camera.y) : undefined;
    for (const [i, car] of cars.entries()) {
      const where = `${time.toFixed(1)} s, car ${car.id} (${car.shape.name}) on ${car.path.id} at ${car.s.toFixed(1)} (${car.x.toFixed(1)}, ${car.y.toFixed(1)})`;
      const was = before.get(car);
      for (const other of cars.slice(i + 1)) {
        if (Math.abs(car.x - other.x) > 9 || Math.abs(car.y - other.y) > 9 || !touching(car, other)) continue;
        const key = `${car.id}/${other.id}`;
        if (!touchingNow.has(key)) found.overlaps.push(`${where} and ${other.id} on ${other.path.id} at ${other.s.toFixed(1)}`);
        touchingNow.add(key);
      }
      // Whoever is going faster when they first touch is the one who ran into the other.
      if (!touchingNow.has(`p${car.id}`) && touching(car, player)) {
        touchingNow.add(`p${car.id}`);
        if (Math.abs(car.v) > player.speed) found.rammed.push(`${where} at ${car.v.toFixed(1)} m/s, player at ${player.speed.toFixed(1)}`);
      }
      if (car.shifts.length && frames % 3 === 0) {
        // The map of the pavements is made of half-metre squares.
        for (const along of [car.halfLength, -car.halfLength]) for (const across of [car.halfWidth - 0.3, 0.3 - car.halfWidth]) {
          if (ground.paved(car.x + along * Math.cos(car.heading) - across * Math.sin(car.heading), car.y + along * Math.sin(car.heading) + across * Math.cos(car.heading))) found.offRoad.push(where);
        }
      }
      if (car.mode.kind === 'driving') {
        found.hardest = Math.min(found.hardest, car.a);
        found.quickest = Math.max(found.quickest, car.a);
      }
      found.longest = Math.max(found.longest, car.waiting);
      if (was) {
        const moved = Math.hypot(car.x - was.x, car.y - was.y);
        found.jump = Math.max(found.jump, moved - Math.max(Math.abs(car.v), Math.abs(was.v)) * dt * 1.35);
        if (!was.shifts && car.shifts.length) found.detours++;
        if (was.kind !== car.mode.kind && car.mode.kind === 'reversing') found.reversals++;
      } else if (time > 1 && traffic.inSight(car)) found.appeared.push(where);
      before.set(car, { x: car.x, y: car.y, heading: car.heading, v: car.v, kind: car.mode.kind, shifts: car.shifts.length, seen: see ? traffic.inSight(car) : (was?.seen ?? true) });
      if (Math.hypot(car.x - player.x, car.y - player.y) < 250) {
        found.near++;
        if (Math.abs(car.v) > 0.5) found.moving++;
      }
    }
    for (const car of before.keys()) if (!cars.includes(car)) before.delete(car);
  }
  found.near /= frames;
  found.moving /= frames;
  return found;
}
