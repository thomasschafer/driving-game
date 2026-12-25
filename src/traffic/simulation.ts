import { type Box, crosses, touching } from '../car/obstacle';
import type { Ground } from '../world/ground';
import { type Ahead, type CarShape, shift, TrafficCar } from './car';
import { type Crossing, type Path, type Point, type Roads, type Side, wrap } from './roads';

/** What the traffic needs to know about the player's car. */
export interface Player extends Box {
  readonly vx: number;
  readonly vy: number;
}

export interface Options {
  /** Cars kept going at once. */
  readonly count: number;
  /** Types of vehicle, one picked at random for each. */
  readonly shapes: readonly CarShape[];
  /** Numbers from 0 to 1. */
  readonly random: () => number;
}

const STEP = 1 / 30;
const LOOK = 130;

// Standard vehicle envelope used to compute zones in traffic_data.py; longer vehicles pad crossings by the difference.
const STD_FRONT = 3.96;
const STD_REAR = 1.12;

// How people drive: metres, seconds and m/s².
const ACCELERATE = 1.5;
/** Seconds ahead at which to picture where the player will be. */
const FORESIGHT = [0.5, 1, 1.6];
const COMFORTABLE = 1.9;
const HARDEST = 8;
const HEADWAY = 1.35;
const GAP = 1.9;
/** How much of a gap to count on being left, which is never quite as little as it could be. */
const SPACE = GAP + 0.6;
/** How far short of a crossing to stop. */
const LINE = 0.5;
/** What's left behind something that doesn't look like moving, so as to have room to steer round it. */
const WIDE_BERTH = 7;
const REVERSE_SPEED = 2.2;
/** Nobody waits between two crossings that are closer than this. */
const WAITING_ROOM = 2;
/** After this many seconds, others let it go first. */
const LONG_WAIT = 10;
/** And after this many they stop, in case it's what they're doing that keeps it there. */
const GIVEN_UP = 90;

const NEAREST = 55;
/** Kept inside World's 420 m loaded-ground radius so traffic never needs unloaded ground. */
const FURTHEST = 390;
/** Seconds after which a car that's stuck goes, once nobody can see it. */
const STUCK = 30;

/** Seconds to cover a distance from a speed, pulling away as drivers do. */
function timeTo(distance: number, speed: number, top = 9): number {
  if (distance <= 0) return 0;
  const v = Math.max(speed, 0);
  const cruise = Math.max(top, v);
  const reaching = (cruise * cruise - v * v) / (2 * ACCELERATE);
  if (reaching >= distance) return (Math.sqrt(v * v + 2 * ACCELERATE * distance) - v) / ACCELERATE;
  return (cruise - v) / ACCELERATE + (distance - reaching) / cruise;
}

/** The Intelligent Driver Model: how hard to brake for something `gap` metres ahead that moves at `leader`. */
function follow(v: number, gap: number, leader: number, least: number, accel = ACCELERATE, headway = HEADWAY): number {
  const wanted = least + Math.max(0, v * headway + (v * (v - leader)) / (2 * Math.sqrt(accel * COMFORTABLE)));
  return accel * (1 - (wanted / Math.max(gap, 0.05)) ** 2);
}

/** Braking evenly to a stand `gap` metres on, once that takes more than a touch of the pedal. */
function stopIn(v: number, gap: number): number {
  const needed = (v * v) / (2 * Math.max(gap, 0.05));
  // Up to there, no faster than leaves an easy stop.
  return needed > 1.2 ? -needed * 1.12 : Math.min(ACCELERATE, 3 * (Math.sqrt(2 * Math.max(gap, 0)) - v));
}

interface Obstruction {
  readonly body: TrafficCar | Player;
  /** How far the car could go before touching it. */
  readonly gap: number;
  /** The body's speed along the car's path. */
  readonly speed: number;
}

function boxOf({ x, y, heading, halfLength, halfWidth }: Box): Box {
  return { x, y, heading, halfLength, halfWidth };
}

/** A search for a way round something, spread over several steps. */
interface Search {
  readonly car: TrafficCar;
  readonly around: TrafficCar | Player;
  next: number;
}

/** Ways round something: how far to the left to go, how long to take over it, and how far to back up first. */
const WAYS = [0, 3, 6].flatMap((back) => [1.2, -1.2, 1.8, -1.8, 2.2, -2.2, 2.6, -2.6, 3, -3].flatMap((offset) => [15, 12, 9].map((length) => ({ back, offset, length }))));

const EMPTY_CARS: readonly TrafficCar[] = [];

/** Cars driving themselves round the town. It knows nothing of how they look. */
export class Traffic {
  readonly cars: TrafficCar[] = [];
  /** Removed so far, by reason. */
  readonly removed = { distant: 0, arrived: 0, stuck: 0, stranded: 0 };
  /** Sparse per-path occupancy and per-zone claims so frame cost stays independent of network size. */
  private readonly onPath = new Map<number, TrafficCar[]>();
  private readonly holders = new Map<number, readonly [Set<TrafficCar>, Set<TrafficCar>]>();
  private readonly approaching = new Map<number, [Approach[], Approach[]]>();
  private readonly busy = new Set<number>();
  private readonly ordinaryShapes: readonly CarShape[];
  private readonly vanShapes: readonly CarShape[];
  private readonly busShapes: readonly CarShape[];
  private player: Player;
  private playerStill = 0;
  /** Where the player's car is likely to be shortly, by how many seconds from now. */
  private readonly forecast: { readonly t: number; readonly box: Box }[] = [];
  private readonly playerAt = new Map<Crossing, number>();
  private visible: (post: number) => boolean;
  private sightDue = 0;
  private spawnDue = 0;
  private made = 0;
  private search: Search | undefined;

  constructor(readonly roads: Roads, private readonly ground: Ground, private readonly options: Options, player: Player) {
    if (!options.shapes.length) throw new Error('Traffic needs at least one type of car');
    this.busShapes = options.shapes.filter((s) => s.kind === 'bus');
    this.vanShapes = options.shapes.filter((s) => s.kind === 'van');
    const nonBus = options.shapes.filter((s) => s.kind !== 'bus');
    this.ordinaryShapes = nonBus.length ? nonBus : options.shapes;
    this.player = player;
    this.visible = roads.viewFrom(player.x, player.y);
    this.populateInitial();
  }

  /** Re-seeds traffic immediately round a new position after jumping anywhere on the map. */
  reset(player: Player, camera: { readonly x: number; readonly y: number } = player): void {
    this.cars.length = 0;
    this.onPath.clear();
    this.holders.clear();
    this.approaching.clear();
    this.busy.clear();
    this.playerAt.clear();
    this.forecast.length = 0;
    this.search = undefined;
    this.player = player;
    this.playerStill = 0;
    this.visible = this.roads.viewFrom(camera.x, camera.y);
    this.sightDue = 0.3;
    this.spawnDue = 0;
    this.populateInitial();
  }

  /** `camera` is where the player is looking from, on the ground. */
  update(dt: number, player: Player, camera: { readonly x: number; readonly y: number }): void {
    this.player = player;
    this.sightDue -= dt;
    if (this.sightDue <= 0) {
      this.sightDue = 0.3;
      this.visible = this.roads.viewFrom(camera.x, camera.y);
    }
    const steps = Math.max(1, Math.ceil(dt / STEP - 1e-6));
    for (let i = 0; i < steps; i++) this.step(dt / steps);
    this.populate(dt);
  }

  /** Whether the player could see any part of a car. */
  inSight(car: TrafficCar): boolean {
    const at = (s: number) => this.visible(this.roads.spotAt(car.path.id, s).post);
    if (at(car.s) || at(car.s + Math.max(5, car.shape.front))) return true;
    return car.isBus && at(Math.max(0, car.s - car.shape.back));
  }

  private populateInitial(): void {
    for (let tries = 0; this.cars.length < this.options.count && tries < 120; tries++) this.spawn(true);
    this.survey();
  }

  private step(dt: number): void {
    this.survey();
    const strays: (TrafficCar | Player)[] = [this.player, ...this.cars.filter((c) => c.astray)];
    this.follow(dt);
    const blocks = this.cars.map((car) => (car.onRoute ? this.obstruction(car, strays) : undefined));
    const leaders = this.cars.map((car) => (car.onRoute ? this.leader(car) : undefined));
    this.foresee(leaders, blocks);
    this.grant(leaders, blocks);
    const wanted = this.cars.map((car, i) => (car.mode.kind === 'driving' ? this.pedals(car, leaders[i], blocks[i]) : 0));
    this.cars.forEach((car, i) => {
      if (car.mode.kind === 'driving') this.drive(car, wanted[i]!, dt, blocks[i]);
      else if (car.mode.kind === 'reversing') this.reverse(car, dt);
      else this.recover(car, dt);
      this.show(car);
    });
    this.searchOn();
  }

  // ---- Who is where

  private survey(): void {
    this.onPath.clear();
    for (const id of this.busy) {
      const pair = this.approaching.get(id);
      if (pair) pair[0].length = pair[1].length = 0;
    }
    this.busy.clear();
    for (const car of this.cars) {
      if (!car.onRoute) {
        // Others steer by where it is now, so it no longer has a claim on where it was going.
        for (const crossing of [...car.held]) this.release(car, crossing);
        continue;
      }
      this.plan(car);
      const list = this.onPath.get(car.path.id);
      if (list) list.push(car);
      else this.onPath.set(car.path.id, [car]);
    }
    for (const list of this.onPath.values()) if (list.length > 1) list.sort((a, b) => a.s - b.s);
  }

  /** Chooses turnings far enough ahead, and lists the crossings on the way. */
  private plan(car: TrafficCar): void {
    let known = -car.s;
    for (let leg = car.leg; leg < car.route.length; leg++) known += car.route[leg]!.length;
    while (known < LOOK) {
      const next = this.choose(car, car.route.at(-1)!);
      if (!next) break;
      car.route.push(next);
      known += next.length;
    }
    const extraFront = Math.max(0, car.shape.front - STD_FRONT);
    const extraBack = Math.max(0, car.shape.back - STD_REAR);
    car.ahead = [];
    let base = -car.s;
    for (let leg = car.leg; leg < car.route.length && base < LOOK; leg++) {
      const path = car.route[leg]!;
      for (const crossing of path.crossings) {
        const to = base + Math.min(crossing.end, path.length) + extraBack;
        if (to <= 0 || this.roads.zones[crossing.zone]!.rule === 'split') continue;
        const from = base + crossing.start - extraFront;
        car.ahead.push({ crossing, from, to });
        let pair = this.approaching.get(crossing.zone);
        if (!pair) {
          pair = [[], []];
          this.approaching.set(crossing.zone, pair);
        }
        pair[crossing.side].push({ car, from });
        this.busy.add(crossing.zone);
      }
      base += path.length;
    }
    for (const crossing of car.held) if (!car.ahead.some((a) => a.crossing === crossing)) this.release(car, crossing);
    // Being in a crossing is as good as having been let into it.
    for (const { crossing, from } of car.ahead) if (from <= 0) this.hold(car, crossing);
    car.free = Infinity;
    for (const { crossing, from } of car.ahead) {
      if (car.held.has(crossing)) continue;
      car.free = from;
      break;
    }
  }

  private choose(car: TrafficCar, path: Path): Path | undefined {
    if (!path.then.length) return undefined;
    let options = path.then.map((id) => this.roads.path(id));
    if (car.isBus) {
      const busOptions = options.filter((o) => o.bus);
      if (!busOptions.length) return undefined;
      options = busOptions;
    }
    const requireGround = this.ground.has(this.player.x, this.player.y);
    const weights = options.map((turn) => {
      const road = turn.kind === 'turn' && turn.then.length ? this.roads.path(turn.then[0]!) : turn;
      // Going off the edge of the map in front of the player would mean stopping there.
      const ends = road.leadsOff !== undefined;
      let weight = turn.weight * (ends ? (this.endInSight(road) ? 1e-6 : 0.5) : 1);
      if (requireGround && !this.ground.has((road.box[0] + road.box[2]) / 2, (road.box[1] + road.box[3]) / 2)) weight *= 1e-4;
      return weight;
    });
    let pick = this.options.random() * weights.reduce((a, b) => a + b, 0);
    return options.find((_, i) => (pick -= weights[i]!) <= 0) ?? options.at(-1);
  }

  /** Whether the player would see a car stop, with nowhere to go, at the end of a road that leaves the map. */
  private endInSight(road: Path): boolean {
    if (road.leadsOff === undefined) return false;
    return this.visible(this.roads.spotAt(road.leadsOff, Infinity).post);
  }

  private zoneHolders(zone: number): readonly [Set<TrafficCar>, Set<TrafficCar>] {
    let pair = this.holders.get(zone);
    if (!pair) {
      pair = [new Set(), new Set()];
      this.holders.set(zone, pair);
    }
    return pair;
  }

  private hold(car: TrafficCar, crossing: Crossing): void {
    car.held.add(crossing);
    this.zoneHolders(crossing.zone)[crossing.side].add(car);
  }

  private release(car: TrafficCar, crossing: Crossing): void {
    car.held.delete(crossing);
    const pair = this.holders.get(crossing.zone);
    if (pair) {
      pair[crossing.side].delete(car);
      if (pair[0].size === 0 && pair[1].size === 0) this.holders.delete(crossing.zone);
    }
  }

  /** Works out which lanes the player is in, and so which crossings they're heading for. */
  private follow(dt: number): void {
    const { player, roads } = this;
    const speed = Math.hypot(player.vx, player.vy);
    const backwards = player.vx * Math.cos(player.heading) + player.vy * Math.sin(player.heading) < 0;
    this.playerStill = speed < 0.3 ? this.playerStill + dt : 0;
    this.playerAt.clear();
    this.forecast.length = 0;
    let lane: { path: Path; s: number; off: number } | undefined;
    const nearest = new Map<number, { s: number; off: number }>();
    const p: Point = { x: 0, y: 0, angle: 0, bend: 0 };
    // Lanes are measured from the rear axle, which is about this far behind the middle of the player's car.
    const [x, y] = [player.x - 1.45 * Math.cos(player.heading), player.y - 1.45 * Math.sin(player.heading)];
    for (const spot of roads.near(x, y)) {
      roads.path(spot.path).at(spot.s, p);
      const off = Math.hypot(p.x - x, p.y - y);
      const turned = Math.abs(wrap(player.heading - p.angle));
      if (off > 2.4 || turned > 0.8) continue;
      if (off < Math.min(1.3, lane?.off ?? Infinity) && turned < 0.25) lane = { path: roads.path(spot.path), s: spot.s, off };
      if (off < (nearest.get(spot.path)?.off ?? Infinity)) nearest.set(spot.path, { s: spot.s, off });
    }
    const visit = (path: Path, base: number, depth: number) => {
      for (const crossing of path.crossings) {
        const to = base + Math.min(crossing.end, path.length);
        if (to <= -1) continue;
        const from = base + crossing.start;
        this.playerAt.set(crossing, Math.min(from, this.playerAt.get(crossing) ?? Infinity));
      }
      const left = base + path.length;
      if (left < LOOK && depth < 6) for (const next of path.then) visit(roads.path(next), left, depth + 1);
    };
    for (const [id, { s }] of nearest) visit(roads.path(id), -s, 0);
    if (speed < 0.5) return;
    // Going along a lane they'll most likely stay in it, and otherwise carry straight on.
    const { halfLength, halfWidth, heading } = player;
    for (const t of FORESIGHT) {
      const d = speed * t;
      if (!lane || backwards) {
        this.forecast.push({ t, box: { x: player.x + player.vx * t, y: player.y + player.vy * t, heading, halfLength, halfWidth } });
        continue;
      }
      const left = lane.s + d - lane.path.length;
      for (const [path, s] of left > 0 && lane.path.then.length ? lane.path.then.map((id) => [roads.path(id), left] as const) : [[lane.path, lane.s + d] as const]) {
        path.at(s, p);
        this.forecast.push({ t, box: { x: p.x + 1.45 * Math.cos(p.angle), y: p.y + 1.45 * Math.sin(p.angle), heading: p.angle, halfLength, halfWidth } });
      }
    }
  }

  /** The car in front, whichever path it's on. */
  private leader(car: TrafficCar): Obstruction | undefined {
    let base = -car.s;
    for (let leg = car.leg; leg < car.route.length && base < 90; leg++) {
      const path = car.route[leg]!;
      let best: { other: TrafficCar; at: number } | undefined;
      for (const other of this.onPath.get(path.id) ?? EMPTY_CARS) {
        if (other === car || (leg === car.leg && (other.s < car.s || (other.s === car.s && other.id < car.id)))) continue;
        best = { other, at: other.s };
        break;
      }
      // Until two turnings part, a car taking the other one is in front just the same.
      for (const crossing of path.crossings) {
        const zone = this.roads.zones[crossing.zone]!;
        if (zone.rule !== 'split') continue;
        const twin = zone.sides[crossing.side === 0 ? 1 : 0];
        for (const other of this.onPath.get(twin.path) ?? EMPTY_CARS) {
          if (other.s > twin.end || (leg === car.leg && other.s <= car.s) || other.s >= (best?.at ?? Infinity)) continue;
          best = { other, at: other.s };
        }
      }
      if (best) return { body: best.other, gap: base + best.at - best.other.shape.back - car.shape.front, speed: best.other.v };
      base += path.length;
    }
    return undefined;
  }

  // ---- Looking where it's going

  private readonly probe: Point = { x: 0, y: 0, angle: 0, bend: 0 };

  /** The first thing in the way that isn't simply another car keeping to its lane. */
  private obstruction(car: TrafficCar, strays: readonly (TrafficCar | Player)[]): Obstruction | undefined {
    const reach = Math.min(60, (car.v * car.v) / 3 + car.v * 1.5 + 9);
    let nearest: Obstruction | undefined;
    for (const body of strays) {
      if (body === car) continue;
      const [dx, dy] = [body.x - car.x, body.y - car.y];
      const speed = Math.hypot(body.vx, body.vy);
      const size = body.halfLength + car.halfLength;
      if (Math.hypot(dx, dy) > reach + size + speed * 2) continue;
      // Where it is now, and where it's about to be if that isn't plain from its place in a lane.
      const consider = (then: Box, from: number, to: number) => {
        const found = this.firstTouch(car, then, from, to);
        if (found === undefined || found >= (nearest?.gap ?? Infinity)) return;
        const { angle } = car.poseAt(found, this.probe);
        nearest = { body, gap: found, speed: speed * Math.cos((then === body ? Math.atan2(body.vy, body.vx) : then.heading) - angle) };
      };
      consider(body, 0, reach);
      const soon = body === this.player ? this.forecast : (body as TrafficCar).onRoute || speed < 0.5 ? [] : FORESIGHT.map((t) => ({ t, box: { ...boxOf(body), x: body.x + body.vx * t, y: body.y + body.vy * t } }));
      for (const { t, box } of soon) consider(box, Math.max(0, car.v * t - 3), Math.min(reach, car.v * t + 5));
    }
    return nearest;
  }

  /** How far a car can go along its route, starting looking from `from`, before it touches a box. */
  private firstTouch(car: TrafficCar, box: Box, from: number, to: number): number | undefined {
    const size = Math.hypot(box.halfLength, box.halfWidth) + Math.hypot(car.halfLength, car.halfWidth) + 0.5;
    const hits = (d: number) => {
      const at = car.boxAt(car.poseAt(d, this.probe));
      if (Math.abs(at.x - box.x) > size || Math.abs(at.y - box.y) > size) return false;
      return touching(at, box, Math.min(0.22, 0.03 + d * 0.05));
    };
    // Something already alongside or behind is somebody else's problem.
    if (from === 0) {
      const ahead = (box.x - car.axle.x) * Math.cos(car.heading) + (box.y - car.axle.y) * Math.sin(car.heading);
      if (ahead < car.shape.wheelbase * 0.4) return undefined;
    }
    let clear = from;
    for (let d = from; ; d = Math.min(d + 1.2, to)) {
      if (hits(d)) {
        if (d === from) return from;
        let hit = d;
        for (let i = 0; i < 6; i++) {
          const middle = (clear + hit) / 2;
          if (hits(middle)) hit = middle;
          else clear = middle;
        }
        return clear;
      }
      clear = d;
      if (d >= to) return undefined;
    }
  }

  // ---- Taking turns

  /** Works out how far each car could get if whatever is stopped now stays stopped. */
  private foresee(leaders: readonly (Obstruction | undefined)[], blocks: readonly (Obstruction | undefined)[]): void {
    const places = new Map(this.cars.map((car, i) => [car, i]));
    const done = new Set<TrafficCar>();
    const visit = (car: TrafficCar, i: number): number => {
      if (done.has(car)) return car.reach;
      done.add(car);
      car.reach = car.onRoute ? Math.max(0, car.free - LINE) : 0;
      const [leader, block] = [leaders[i], blocks[i]];
      if (leader) {
        const other = leader.body as TrafficCar;
        car.reach = Math.min(car.reach, Math.max(0, leader.gap - SPACE + visit(other, places.get(other)!)));
      }
      if (block && block.speed < 1) car.reach = Math.min(car.reach, Math.max(0, block.gap - SPACE));
      if (car.mode.kind === 'reversing') car.reach = 0;
      return car.reach;
    };
    this.cars.forEach(visit);
  }

  private grant(leaders: readonly (Obstruction | undefined)[], blocks: readonly (Obstruction | undefined)[]): void {
    const asking = this.cars.flatMap((car, i) => {
      if (car.mode.kind !== 'driving' || car.free > (car.v * car.v) / 3.2 + car.v + 6) return [];
      return [{ car, i, due: timeTo(car.free, car.v) - Math.max(0, car.waiting - LONG_WAIT) * 2 }];
    });
    asking.sort((a, b) => a.due - b.due || a.car.id - b.car.id);
    for (const { car, i } of asking) {
      // Crossings too close together to stop between have to be taken in one go.
      const first = car.ahead.findIndex((a) => !car.held.has(a.crossing));
      if (first < 0) continue;
      const group: Ahead[] = [];
      let end = -Infinity;
      for (const next of car.ahead.slice(first)) {
        if (group.length && next.from > end + WAITING_ROOM) break;
        group.push(next);
        end = Math.max(end, next.to);
      }
      // Nobody drives into a crossing that they can't get out of.
      const [leader, block] = [leaders[i], blocks[i]];
      if (leader && leader.gap - SPACE + (leader.body as TrafficCar).reach < end) {
        car.barred = 'full';
        continue;
      }
      if (block && block.speed < 3 && block.gap - SPACE < end) {
        car.barred = 'full';
        continue;
      }
      const clear = timeTo(end, car.v);
      car.barred = undefined;
      if (group.every((a) => car.held.has(a.crossing) || this.mayTake(car, a.crossing, clear))) {
        for (const { crossing } of group) this.hold(car, crossing);
        car.free = car.ahead.find((a) => !car.held.has(a.crossing))?.from ?? Infinity;
      }
    }
  }

  /** Whether it's this car's turn at a crossing that it would be clear of in `clear` seconds. */
  private mayTake(car: TrafficCar, { zone: id, side }: Crossing, clear: number): boolean {
    const zone = this.roads.zones[id]!;
    const theirs: Side = side === 0 ? 1 : 0;
    if (this.holders.get(id)?.[theirs].size) {
      car.barred = id;
      return false;
    }
    const givesWay = zone.rule === (side === 0 ? 'first' : 'second');
    const hurry = car.waiting > LONG_WAIT;
    for (const { car: other, from } of this.approaching.get(id)?.[theirs] ?? []) {
      if (other === car || other.mode.kind !== 'driving') continue;
      const stopped = other.v < 0.4;
      if (stopped && other.barred !== 'full' && other.waiting > LONG_WAIT && other.waiting < GIVEN_UP && other.waiting > car.waiting && other.free < 3 && !this.obstructs(car, other)) return false;
      if (givesWay && !stopped && !hurry && timeTo(from, other.v, other.v) < clear + 0.8) return false;
    }
    const from = this.playerAt.get(zone.sides[theirs]);
    if (from === undefined) return true;
    const speed = Math.hypot(this.player.vx, this.player.vy);
    if (from <= 0) return this.playerStill > 4;
    const arrives = speed > 0.6 ? from / speed : Infinity;
    const courtesy = zone.rule === 'either' || givesWay ? clear + 1.5 : Math.min(clear + 1, 3);
    return arrives > courtesy;
  }

  /** Whether one car is standing somewhere that another needs, in which case waiting for it would do no good. */
  private obstructs(car: TrafficCar, other: TrafficCar): boolean {
    return other.ahead.some(({ crossing: { zone, side } }) => this.holders.get(zone)?.[side === 0 ? 1 : 0].has(car) ?? false);
  }

  // ---- Driving

  /** The acceleration a driver would choose. */
  private pedals(car: TrafficCar, leader: Obstruction | undefined, block: Obstruction | undefined): number {
    const { v } = car;
    const accel = car.isBus ? ACCELERATE * 0.65 : ACCELERATE;
    // As fast as the road allows here, or as would still let it slow comfortably for what's coming.
    let allowed = Infinity;
    let [leg, base] = [car.leg, -car.s];
    const reach = (v * v) / 2.2 + 6;
    for (let d = 0; d <= reach; d += 2) {
      while (base + car.route[leg]!.length < d && leg < car.route.length - 1) base += car.route[leg++]!.length;
      const limit = car.route[leg]!.speed(d - base) * car.temper;
      allowed = Math.min(allowed, Math.sqrt(limit * limit + 2.2 * d));
    }
    if (car.shifts.length) allowed = Math.min(allowed, 4);
    let a = v < allowed ? accel * (1 - (v / Math.max(allowed, 0.1)) ** 4) : Math.max(-3, -2.5 * (v - allowed));
    if (leader) a = Math.min(a, follow(v, leader.gap, leader.speed, GAP, accel));
    if (block) {
      const settled = block.body === this.player ? this.playerStill > 1.5 : block.speed < 0.2;
      const oncoming = block.speed < -0.5;
      a = Math.min(a, follow(v, block.gap, block.speed, settled && !car.shifts.length ? WIDE_BERTH : oncoming ? 3.5 : GAP, accel));
    }
    if (car.free < Infinity) a = Math.min(a, stopIn(v, car.free - LINE));
    if (!car.route.at(-1)!.then.length) {
      const end = car.route.slice(car.leg).reduce((sum, p) => sum + p.length, 0) - car.s;
      if (end < 90 && this.endInSight(car.route.at(-1)!)) a = Math.min(a, stopIn(v, end - 1.5));
    }
    return Math.max(-HARDEST, a);
  }

  private drive(car: TrafficCar, wanted: number, dt: number, block: Obstruction | undefined): void {
    // Feet take a moment to move, though not in an emergency.
    const rate = wanted < -3.2 ? 60 : wanted < car.a ? 7 : 4;
    car.a += Math.max(-rate * dt, Math.min(rate * dt, wanted - car.a));
    const before = car.v;
    car.v = Math.max(0, car.v + car.a * dt);
    // Settle rather than creep the last few centimetres.
    if (car.v < 0.12 && wanted < 0.2) car.v = 0;
    if (car.v === 0 && car.a < 0) car.a = 0;
    car.travel(((before + car.v) / 2) * dt);
    car.waiting = car.v < 0.3 ? car.waiting + dt : 0;
    car.patience = Math.max(0, car.patience - dt);
    if (block && !car.isBus && car.v < 0.1 && car.waiting > 3 && car.patience === 0 && block.gap < 12 && !this.search) this.lookRound(car, block);
  }

  /** Backs up slowly, keeping off whatever's behind. */
  private reverse(car: TrafficCar, dt: number): void {
    if (car.mode.kind !== 'reversing') return;
    const left = car.odometer - car.mode.until;
    let room = Math.min(left, car.s + car.route.slice(0, car.leg).reduce((sum, p) => sum + p.length, 0));
    // Not into the way of anybody who's been let through since.
    for (const [path, past] of [[car.path, car.s - car.path.length], [car.route[car.leg - 1], car.s]] as const) {
      // `past` is how far the car is beyond the end of the path.
      for (const { zone, side, end } of path?.crossings ?? []) {
        const back = past + path!.length - Math.min(end, path!.length);
        if (back >= 0 && this.roads.zones[zone]!.rule !== 'split' && this.holders.get(zone)?.[side === 0 ? 1 : 0].size) room = Math.min(room, Math.max(0, back - 0.3));
      }
    }
    const behind = this.follower(car);
    if (behind) {
      room = Math.min(room, behind.gap - 1.2);
      // Ask whoever's behind to back up too.
      if (behind.gap < 2.5 && behind.car.mode.kind === 'driving' && behind.car.v < 0.1 && left > 1) behind.car.mode = { kind: 'reversing', until: behind.car.odometer - left };
    }
    for (const body of [this.player, ...this.cars]) {
      if (body === car || Math.hypot(body.x - car.x, body.y - car.y) > 14) continue;
      const behindIt = (body.x - car.x) * Math.cos(car.heading) + (body.y - car.y) * Math.sin(car.heading) < 0;
      for (let d = 0; behindIt && d < 3; d += 0.3) {
        if (touching(car.boxAt(car.poseAt(-d, this.probe)), body, 0.15, 0.5)) {
          room = Math.min(room, d - 0.3);
          break;
        }
      }
    }
    const target = room > 0.05 ? -Math.min(REVERSE_SPEED, Math.sqrt(2 * 0.8 * room)) : 0;
    const before = car.v;
    car.v = target < car.v ? Math.max(target, car.v - 1.0 * dt) : Math.min(target, car.v + 3 * dt);
    car.a = dt > 0 ? (car.v - before) / dt : 0;
    if (left <= 0.08 || (car.v > -0.05 && room <= 0.05)) {
      car.v = car.a = 0;
      car.shifts = car.mode.then?.() ?? car.shifts;
      car.mode = { kind: 'driving' };
      car.patience = 1;
      // It has made way, so let somebody else through.
      for (const { crossing, from } of car.ahead) if (from > 0 && car.held.has(crossing)) this.release(car, crossing);
    }
    car.travel(((before + car.v) / 2) * dt);
    car.waiting += dt;
  }

  /** The car behind, if it's following the same way. */
  private follower(car: TrafficCar): { car: TrafficCar; gap: number } | undefined {
    let nearest: { car: TrafficCar; gap: number } | undefined;
    const consider = (path: number, base: number, limit: number) => {
      for (const other of this.onPath.get(path) ?? EMPTY_CARS) {
        if (other === car || other.s > limit) continue;
        const gap = base - other.s - car.shape.back - other.shape.front;
        if (gap < (nearest?.gap ?? 30)) nearest = { car: other, gap };
      }
    };
    consider(car.path.id, car.s, car.s);
    for (const id of car.path.from) {
      const { length, from } = this.roads.path(id);
      consider(id, car.s + length, Infinity);
      for (const earlier of from) consider(earlier, car.s + length + this.roads.path(earlier).length, Infinity);
    }
    return nearest;
  }

  /** After a knock: slide to a halt, take stock, and then drive on if possible. */
  private recover(car: TrafficCar, dt: number): void {
    car.a = 0;
    car.waiting += dt;
    const { mode } = car;
    if (car.slipping) {
      const before = { x: car.x, y: car.y, heading: car.heading };
      car.slide(dt);
      const into = this.cars.find((other) => other !== car && Math.hypot(other.x - car.x, other.y - car.y) < 10 && touching(car, other) && !touching({ ...car, ...before, halfLength: car.halfLength, halfWidth: car.halfWidth }, other));
      if (into || this.hitsWall(car)) {
        if (into) into.hit(car.vx * car.shape.mass * 0.5, car.vy * car.shape.mass * 0.5, (car.x + into.x) / 2, (car.y + into.y) / 2);
        car.stopAt(before);
        car.wedged = true;
      }
      if (mode.kind === 'struck') mode.still = 0;
      return;
    }
    if (mode.kind !== 'struck') return;
    mode.still += dt;
    if (mode.still < 5) return;
    car.wedged = false;
    if (Math.hypot(this.player.x - car.x, this.player.y - car.y) < 3.5 && mode.still < 12) return;
    if (!car.rejoin() || this.cars.some((other) => other !== car && other.onRoute && Math.hypot(other.x - car.x, other.y - car.y) < 10 && touching(car, other))) car.mode = { kind: 'stranded' };
  }

  private hitsWall(box: Box, margin = 0): boolean {
    for (const [x1, y1, x2, y2] of this.ground.wallsNear(box.x, box.y)) if (crosses(box, x1, y1, x2, y2, margin)) return true;
    return false;
  }

  // ---- Getting round things

  private lookRound(car: TrafficCar, { body, speed }: Obstruction): void {
    if (Math.abs(speed) > 0.2 || (body === this.player && this.playerStill < 2.5)) return;
    if (body instanceof TrafficCar && body.mode.kind === 'driving' && !body.shifts.length) return;
    this.search = { car, around: body, next: 0 };
  }

  /** Tries another couple of ways round, so that no one frame does all the work. */
  private searchOn(): void {
    const { search } = this;
    if (!search) return;
    const { car, around } = search;
    if (!this.cars.includes(car) || car.mode.kind !== 'driving' || car.v > 0.1) {
      this.search = undefined;
      return;
    }
    for (let i = 0; i < 2; i++) {
      const way = WAYS[search.next++];
      if (!way) {
        this.search = undefined;
        car.patience = 2.5;
        this.backOff(car, around);
        return;
      }
      const shifts = this.wayRound(car, around, way);
      if (!shifts) continue;
      this.search = undefined;
      if (way.back) {
        car.mode = { kind: 'reversing', until: car.odometer - way.back, then: () => this.wayRound(car, around, { ...way, back: 0 }) };
        car.patience = 0;
      } else car.shifts = shifts;
      return;
    }
  }

  /** The shifts that take a car round something, once it has gone `back`, if there's room and nobody's coming. */
  private wayRound(car: TrafficCar, around: Box, { back, offset, length }: (typeof WAYS)[number]): TrafficCar['shifts'] | undefined {
    if (car.shifts.length) return undefined;
    const p: Point = { x: 0, y: 0, angle: 0, bend: 0 };
    const queue = new Set<TrafficCar>([car]);
    if (back) {
      // One or two cars behind can shuffle back as well, but not a whole queue.
      let [last, room] = [car, 0];
      for (let i = 0; room < back + 1.5; i++) {
        const behind = this.follower(last);
        if (!behind) break;
        if (i === 2 || behind.car.mode.kind !== 'driving') return undefined;
        room += Math.max(0, behind.gap - 1.5);
        last = behind.car;
        queue.add(last);
      }
      if (last.s < back + 0.5) return undefined;
    }
    // Where the far end of the thing is, along the lane.
    const { x, y } = car.poseAt(0, p, []);
    const past = (around.x - x) * Math.cos(p.angle) + (around.y - y) * Math.sin(p.angle) + around.halfLength + car.shape.back + 0.6;
    const start = car.odometer - back;
    const out = shift(start, length, 0, 0, offset);
    const hold = Math.max(length, past + back) - length;
    const shifts = [out, ...(hold > 0.1 ? [shift(out.to, hold, offset, 0, offset)] : [])];
    shifts.push(shift(shifts.at(-1)!.to, length + 3, offset, 0, 0));
    const total = shifts.at(-1)!.to - start;
    const others = new Map<number, [number, number]>();
    const mine = new Set(car.route.map((r) => r.id));
    for (let d = 0; d <= total; d += 0.6) {
      car.poseAt(d - back, p, shifts);
      if (Math.abs(p.bend) > 0.235) return undefined;
      const box = car.boxAt(p);
      if (touching(box, around, 0.25)) return undefined;
      const [c, n] = [Math.cos(p.angle), Math.sin(p.angle)];
      const { front, half, back: tail } = car.shape;
      for (const [along, across] of [[front, half], [front, -half], [-tail, half], [-tail, -half]] as const) {
        if (this.ground.paved(p.x + along * c - across * n, p.y + along * n + across * c)) return undefined;
      }
      if (this.hitsWall(box, 0.12)) return undefined;
      for (const other of this.cars) if (!queue.has(other) && Math.hypot(other.x - box.x, other.y - box.y) < 10 && !(other.v > 1) && touching(box, other, 0.25)) return undefined;
      for (const spot of this.roads.near(box.x, box.y)) {
        if (mine.has(spot.path)) continue;
        this.roads.path(spot.path).at(spot.s, p);
        const [dx, dy] = [p.x - box.x, p.y - box.y];
        if (Math.abs(dy * c - dx * n) > 2.2 || Math.abs(dx * c + dy * n) > 5) continue;
        const range = others.get(spot.path);
        others.set(spot.path, range ? [Math.min(range[0], spot.s), Math.max(range[1], spot.s)] : [spot.s, spot.s]);
      }
    }
    // Wait for a gap in what's coming the other way.
    const needed = total / 3.8 + 1.5;
    for (const other of this.cars) {
      if (other === car || !other.onRoute) continue;
      let base = -other.s;
      for (const path of other.route.slice(other.leg)) {
        const range = others.get(path.id);
        if (range && base + range[1] > -3 && (base + range[0] <= 0 || timeTo(base + range[0], other.v, Math.max(other.v, 5)) < needed) && !(other.v < 0.1 && base + range[0] > 6)) return undefined;
        base += path.length;
      }
    }
    return shifts;
  }

  /** Nose to nose with no way round: go back to where there's room to pass. */
  private backOff(car: TrafficCar, around: TrafficCar | Player): void {
    if (Math.cos(around.heading - car.heading) > -0.3) return;
    if (Math.hypot(around.x - car.x, around.y - car.y) > 15) return;
    // To the start of the narrow part, or on a one-way street far enough to show willing.
    const inside = this.roads.path(car.path.id).crossings.filter((c) => car.held.has(c) && c.start <= car.s);
    const back = inside.length ? car.s - Math.min(...inside.map((c) => c.start)) + 1 : 9;
    const known = car.s + car.route.slice(0, car.leg).reduce((sum, p) => sum + p.length, 0);
    const until = car.odometer - Math.min(back, 95, known - 0.2);
    if (car.odometer - until > 1) car.mode = { kind: 'reversing', until };
  }

  // ---- Lights

  private show(car: TrafficCar): void {
    if (car.mode.kind === 'struck' || car.mode.kind === 'stranded') {
      car.signal = 'hazards';
      car.braking = car.mode.kind === 'struck' && car.mode.still < 1;
      return;
    }
    if (car.mode.kind === 'reversing') car.braking = car.a > 0.3;
    else if (car.a < -0.75 || car.v < 0.05) car.braking = true;
    else if (car.a > -0.25) car.braking = false;
    if (car.shifts.length) {
      const [now] = car.sideways(car.odometer + 4);
      const [before] = car.sideways(car.odometer);
      car.signal = now - before > 0.03 ? 'left' : now - before < -0.03 ? 'right' : car.signal === 'hazards' ? 'none' : car.signal;
      return;
    }
    const next = car.nextTurn();
    car.signal = next && next.turn !== 'ahead' && next.from < Math.max(28, car.v * 4) ? next.turn : 'none';
    // Off a roundabout to the left.
    if (next && next.from < 0 && next.to - next.from > 60) car.signal = -next.from > (next.to - next.from) * 0.5 ? 'left' : car.signal;
  }

  // ---- Coming and going

  private populate(dt: number): void {
    const requireGround = this.ground.has(this.player.x, this.player.y);
    for (let i = this.cars.length - 1; i >= 0; i--) {
      const car = this.cars[i]!;
      if (this.inSight(car)) {
        car.unseen = 0;
        continue;
      }
      car.unseen += dt;
      if (car.unseen < 1) continue;
      const distance = Math.hypot(car.x - this.player.x, car.y - this.player.y);
      // Whoever is leaving the map can go as soon as they're out of sight.
      const ended = car.path.leadsOff !== undefined;
      const reason = ended ? 'arrived' : car.mode.kind === 'stranded' ? 'stranded' : distance > FURTHEST || (requireGround && !this.ground.has(car.x, car.y)) ? 'distant' : car.waiting > STUCK && distance > 30 ? 'stuck' : undefined;
      if (!reason) continue;
      this.removed[reason]++;
      this.remove(car);
    }
    this.spawnDue -= dt;
    if (this.cars.length < this.options.count && this.spawnDue <= 0) {
      this.spawnDue = 0.35;
      this.spawn(false);
    }
  }

  private remove(car: TrafficCar): void {
    for (const crossing of [...car.held]) this.release(car, crossing);
    const idx = this.cars.indexOf(car);
    if (idx >= 0) this.cars.splice(idx, 1);
    const list = this.onPath.get(car.path.id);
    if (list) {
      const li = list.indexOf(car);
      if (li >= 0) list.splice(li, 1);
    }
  }

  /** Whether anybody on the other path is using a zone. */
  private taken({ zone, side }: Crossing): boolean {
    const theirs = this.roads.zones[zone]!.sides[side === 0 ? 1 : 0];
    if (this.holders.get(zone)?.[side === 0 ? 1 : 0].size) return true;
    const onTheirs = this.onPath.get(theirs.path);
    if (onTheirs) return onTheirs.some((c) => c.s > theirs.start - 1 && c.s < theirs.end + 1);
    return this.cars.some((c) => c.path.id === theirs.path && c.s > theirs.start - 1 && c.s < theirs.end + 1);
  }

  /** Picks a vehicle shape suited to the road: buses only on bus-safe main roads, vans more common on main roads. */
  private pickShape(path: Path, s: number): CarShape {
    const { random } = this.options;
    const maxBuses = Math.min(2, Math.max(1, Math.floor(this.options.count / 10)));
    if (path.bus && this.busShapes.length && path.length - s > 25) {
      const busesNow = this.cars.reduce((n, c) => n + (c.isBus ? 1 : 0), 0);
      if (busesNow < maxBuses && random() < 0.35) {
        return this.busShapes[Math.floor(random() * this.busShapes.length)]!;
      }
    }
    if (path.weight >= 4 && this.vanShapes.length && random() < 0.22) {
      return this.vanShapes[Math.floor(random() * this.vanShapes.length)]!;
    }
    return this.ordinaryShapes[Math.floor(random() * this.ordinaryShapes.length)]!;
  }

  /** Adds a car somewhere nearby out of sight, or anywhere nearby at the `beginning`, before the player has seen anything. */
  private spawn(beginning: boolean): void {
    const { random } = this.options;
    const nearby = this.roads.pathsNear(this.player.x, this.player.y, FURTHEST - 30);
    const roads = nearby.filter((p) => p.kind === 'road' && p.length >= 22);
    if (!roads.length) return;

    const p: Point = { x: 0, y: 0, angle: 0, bend: 0 };
    const requireGround = this.ground.has(this.player.x, this.player.y);
    let best: { path: Path; s: number; score: number } | undefined;
    const tries = Math.min(50, Math.max(20, roads.length * 2));
    for (let i = 0; i < tries; i++) {
      const path = roads[Math.floor(random() * roads.length)]!;
      const marginEnd = Math.min(45, Math.max(12, path.length * 0.35));
      const usable = path.length - 3 - marginEnd;
      if (usable <= 1) continue;
      const s = 3 + random() * usable;
      const seen = (at: number) => this.visible(this.roads.spotAt(path.id, at).post);
      if (!beginning) {
        let inView = false;
        for (let d = -6; d <= 12; d += 2) {
          if (seen(Math.max(0, s + d))) {
            inView = true;
            break;
          }
        }
        if (inView) continue;
      }
      if (this.endInSight(path)) continue;
      // Not where it would have to stop at once, nor among anybody coming the other way.
      if (path.crossings.some((c) => s > c.start - 35 && s < c.end + 2 && (s < c.start + 1 || c.end > path.length - 5 || this.taken(c)))) continue;
      path.at(s, p);
      if (requireGround) {
        const [c, sn] = [Math.cos(p.angle), Math.sin(p.angle)];
        if (!this.ground.has(p.x, p.y) || !this.ground.has(p.x + 5 * c, p.y + 5 * sn) || !this.ground.has(p.x - 3 * c, p.y - 3 * sn)) continue;
      }
      const distance = Math.hypot(p.x - this.player.x, p.y - this.player.y);
      if (distance < (beginning ? 25 : NEAREST) || distance > FURTHEST - 35) continue;
      if (this.cars.some((c) => Math.hypot(c.x - p.x, c.y - p.y) < 30)) continue;
      // Main roads carry noticeably more traffic than closes.
      const score = random() * path.weight ** 0.85 * (distance < 240 ? 1 : 0.25);
      if (score > (best?.score ?? 0)) best = { path, s, score };
    }
    if (!best) return;
    const shape = this.pickShape(best.path, best.s);
    // Double-check extra bus visibility & spacing before committing a bus.
    if (shape.kind === 'bus') {
      if (!beginning && this.visible(this.roads.spotAt(best.path.id, best.s + shape.front).post)) return;
      best.path.at(best.s, p);
      if (this.cars.some((c) => Math.hypot(c.x - p.x, c.y - p.y) < 40)) return;
    }
    const temper = shape.kind === 'bus' ? 0.85 + random() * 0.1 : 0.88 + random() * 0.16;
    const car = new TrafficCar(this.made++, shape, best.path, best.s, temper);
    // Slow enough to stop comfortably for anything ahead, upcoming crossings, or a slow turn at the end of the road.
    const nearest = Math.min(...[this.player, ...this.cars].map((c) => Math.hypot(c.x - car.x, c.y - car.y)));
    let safeV = Math.min(car.v, Math.sqrt(3 * Math.max(0, nearest - 14)));
    for (let d = 4; d <= 24; d += 4) {
      if (best.s + d <= best.path.length) safeV = Math.min(safeV, best.path.speed(best.s + d) * temper);
    }
    const nextCrossing = best.path.crossings.find((c) => c.start > best.s && this.roads.zones[c.zone]!.rule !== 'split');
    if (nextCrossing) safeV = Math.min(safeV, Math.sqrt(3.0 * Math.max(0, nextCrossing.start - best.s - 2)));
    safeV = Math.min(safeV, Math.sqrt(3.0 * Math.max(0, best.path.length - best.s)));
    car.v = safeV;
    this.cars.push(car);
  }
}

interface Approach {
  readonly car: TrafficCar;
  /** How far its rear axle is from the start of the crossing. */
  readonly from: number;
}
