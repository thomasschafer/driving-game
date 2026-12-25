import { describe, expect, it } from 'vitest';
import { EX90 } from '../car/spec';
import { crosses, touching } from '../car/obstacle';
import { Vehicle } from '../car/vehicle';
import { ground, meta, read } from '../world/testing';
import { BUS_SHAPE, type TrafficCar } from './car';
import { type Point, Roads, wrap } from './roads';
import { Bystander, carShapes, type Findings, rawRoadData, roadNear, roads, seeded, shapes, Stand, trial } from './trial';
import { type Player, Traffic } from './simulation';

const point = (): Point => ({ x: 0, y: 0, angle: 0, bend: 0 });
const DT = 1 / 30;

/** Distance from (x, y) to the closest segment of the 4 km loop that ground.json / kerb.png cover. */
function distanceToLoop(x: number, y: number): number {
  let best = Infinity;
  for (const route of Object.values(meta.routes)) {
    for (let i = 1; i < route.length; i++) {
      const [ax, ay] = route[i - 1]!;
      const [bx, by] = route[i]!;
      const [wx, wy] = [bx - ax, by - ay];
      const t = Math.max(0, Math.min(1, ((x - ax) * wx + (y - ay) * wy) / Math.max(wx * wx + wy * wy, 1e-9)));
      const d = Math.hypot(x - ax - t * wx, y - ay - t * wy);
      if (d < best) best = d;
    }
  }
  return best;
}

/** True inside the real built interior of ground.json / kerb.png (clear of its 230 m cutoff cap and 4 outer perimeter walls). */
function withinBuiltLoop(x: number, y: number): boolean {
  const insideBox = x > meta.x0 + 8 && y > meta.y0 + 8 && x < meta.x0 + (meta.cols - 5) * meta.cell && y < meta.y0 + (meta.rows - 5) * meta.cell;
  return insideBox && distanceToLoop(x, y) < 216;
}

function expectSafe(found: Findings): void {
  expect(found.overlaps).toEqual([]);
  expect(found.rammed).toEqual([]);
  expect(found.offRoad).toEqual([]);
  expect(found.appeared).toEqual([]);
  expect(found.jump).toBeLessThan(0.02);
  expect(found.quickest).toBeLessThan(1.6);
}

describe('the lanes', () => {
  // If this fails after rebuilding the streets, run tools/world/traffic_data.py: the parked cars have probably moved.
  it('keep off the pavement and clear of everything solid', () => {
    const wide = { halfLength: Math.max(...carShapes.map((s) => (s.front + s.back) / 2)), halfWidth: Math.max(...carShapes.map((s) => s.half)) };
    const wrong: string[] = [];
    const p = point();
    for (const { path, s } of roads.spots) {
      roads.path(path).at(s, p);
      const [c, n] = [Math.cos(p.angle), Math.sin(p.angle)];
      const box = { x: p.x + 1.42 * c, y: p.y + 1.42 * n, heading: p.angle, ...wide };
      if (!withinBuiltLoop(box.x, box.y)) continue;
      for (const [x1, y1, x2, y2] of ground.wallsNear(box.x, box.y)) {
        if (Math.hypot(x2 - x1, y2 - y1) > 400) continue;
        if (crosses(box, x1, y1, x2, y2)) wrong.push(`path ${path} hits something at ${s} m (${box.x.toFixed(1)}, ${box.y.toFixed(1)})`);
      }
      for (const along of [-1, 1]) for (const across of [-1, 1]) {
        const [a, b] = [along * wide.halfLength, across * (wide.halfWidth - 0.4)];
        if (ground.paved(box.x + a * c - b * n, box.y + a * n + b * c)) wrong.push(`path ${path} is on the pavement at ${s} m (${box.x.toFixed(1)}, ${box.y.toFixed(1)})`);
      }
    }
    expect(wrong).toEqual([]);
  });

  it('keep bus-safe paths clear of everything solid and off the pavement for a full bus', () => {
    const busPaths = roads.paths.filter((p) => p.bus);
    expect(busPaths.length).toBeGreaterThan(50);
    const halfLength = (BUS_SHAPE.front + BUS_SHAPE.back) / 2;
    const ahead = (BUS_SHAPE.front - BUS_SHAPE.back) / 2;
    const wrong: string[] = [];
    const p = point();
    for (const path of busPaths) {
      expect(path.leadsOff !== undefined || path.then.some((id) => roads.path(id).bus), `bus path ${path.id} has no bus-safe exit`).toBe(true);
      for (let s = 0; s <= path.length; s += 2) {
        path.at(s, p);
        const [c, n] = [Math.cos(p.angle), Math.sin(p.angle)];
        const box = { x: p.x + ahead * c, y: p.y + ahead * n, heading: p.angle, halfLength, halfWidth: BUS_SHAPE.half };
        if (!withinBuiltLoop(box.x, box.y)) continue;
        for (const [x1, y1, x2, y2] of ground.wallsNear(box.x, box.y)) {
          if (Math.hypot(x2 - x1, y2 - y1) > 400) continue;
          if (crosses(box, x1, y1, x2, y2)) wrong.push(`bus path ${path.id} hits something at ${s} m (${box.x.toFixed(1)}, ${box.y.toFixed(1)})`);
        }
        for (const along of [-1, 1]) for (const across of [-1, 1]) {
          const [a, b] = [along * halfLength, across * (BUS_SHAPE.half - 0.4)];
          if (ground.paved(box.x + a * c - b * n, box.y + a * n + b * c)) wrong.push(`bus path ${path.id} is on the pavement at ${s} m (${box.x.toFixed(1)}, ${box.y.toFixed(1)})`);
        }
      }
    }
    expect(wrong).toEqual([]);
  });

  it('are on the left wherever two cars can pass', () => {
    const [p, q] = [point(), point()];
    const wrong: string[] = [];
    let passed = 0;
    for (const spot of roads.spots) {
      const path = roads.path(spot.path);
      if (path.kind !== 'road' || path.crossings.some((c) => spot.s > c.start - 1 && spot.s < c.end + 1)) continue;
      path.at(spot.s, p);
      for (const other of roads.near(p.x, p.y)) {
        const theirs = roads.path(other.path);
        if (theirs.kind !== 'road') continue;
        theirs.at(other.s, q);
        const [dx, dy] = [q.x - p.x, q.y - p.y];
        if (Math.abs(wrap(q.angle - p.angle)) < 2.8 || Math.abs(dx * Math.cos(p.angle) + dy * Math.sin(p.angle)) > 1.1) continue;
        // Ignore a separate parallel frontage road of a different class or more than a lane width away.
        if (Math.hypot(dx, dy) > 4.6 || theirs.weight !== path.weight) continue;
        const left = dy * Math.cos(p.angle) - dx * Math.sin(p.angle);
        if (left > -2) wrong.push(`paths ${path.id} and ${theirs.id} at ${spot.s} m`);
        passed++;
      }
    }
    expect(passed).toBeGreaterThan(1000);
    expect(wrong).toEqual([]);
  });

  it('join up smoothly', () => {
    const [p, q] = [point(), point()];
    for (const path of roads.paths) {
      for (const next of path.then) {
        path.at(path.length, p);
        roads.path(next).at(0, q);
        expect(Math.hypot(p.x - q.x, p.y - q.y)).toBeLessThan(0.01);
        expect(Math.abs(wrap(p.angle - q.angle))).toBeLessThan(0.01);
        expect(Math.abs(p.bend - q.bend)).toBeLessThan(0.02);
      }
    }
  });

  it('stay connected without leading anyone into an interior dead end', () => {
    expect(roads.paths.length).toBeGreaterThan(1000);
    const seed = roads.paths.find((p) => p.kind === 'road' && p.town)!;
    expect(seed).toBeDefined();
    const walk = (start: number, step: (id: number) => readonly number[]) => {
      const seen = new Set([start]);
      const queue = [start];
      while (queue.length) {
        for (const next of step(queue.pop()!)) {
          if (!seen.has(next)) {
            seen.add(next);
            queue.push(next);
          }
        }
      }
      return seen;
    };
    const forward = walk(seed.id, (id) => roads.path(id).then);
    const backward = walk(seed.id, (id) => roads.path(id).from);
    for (const path of roads.paths) {
      expect(path.then.length > 0 || path.leadsOff !== undefined, `path ${path.id} is a dead end`).toBe(true);
      expect(forward.has(path.id) || backward.has(path.id), `path ${path.id} is disconnected from the town`).toBe(true);
    }
  });

  it('run one way along the High Street and up from it to Bridge Road', () => {
    const p = point();
    for (const [from, to, way] of [[230, 600, 1], [20, 170, -1]] as const) {
      const route = meta.routes.town!;
      let along = 0;
      for (let i = 1; i < route.length; i++) {
        const [[ax, ay], [bx, by]] = [route[i - 1]!, route[i]!];
        const length = Math.hypot(bx - ax, by - ay);
        if (along > from && along + length < to && length > 4) {
          const near = [...roads.near((ax + bx) / 2, (ay + by) / 2)].filter((s) => {
            const path = roads.path(s.path);
            return path.kind === 'road' || (path.kind === 'turn' && path.turn === 'ahead');
          });
          expect(near.length).toBeGreaterThan(0);
          for (const spot of near) {
            roads.path(spot.path).at(spot.s, p);
            if (Math.hypot(p.x - (ax + bx) / 2, p.y - (ay + by) / 2) < 5) expect(Math.cos(p.angle - Math.atan2(by - ay, bx - ax)) * way).toBeGreaterThan(0.6);
          }
        }
        along += length;
      }
    }
  });

  it('stays under 4 MB uncompressed and loads lazily well within 200 ms', () => {
    const bytes = read('traffic.json').byteLength;
    expect(bytes).toBeLessThan(4 * 1024 * 1024);
    const start = performance.now();
    const fresh = new Roads(rawRoadData);
    const elapsed = performance.now() - start;
    expect(fresh.paths.length).toBe(roads.paths.length);
    expect(elapsed).toBeLessThan(120);
  });
});

describe('traffic', () => {
  const places: readonly (readonly [string, number, number, number])[] = [
    ['High Street', 1, 180, -10],
    ['Bridge Road roundabout', 2, 314, 225],
    ['Meadrow / Farncombe', 3, 598, 1000],
    ['Farncombe station', 4, 455, 1222],
    ['Chalk Road roundabout', 5, 422, 465],
    ['Ockford gyratory', 6, -265, -165],
    ['Portsmouth Road roundabout', 7, -720, -565],
    ['Binscombe / Furze Lane', 8, 250, 2100],
    ['Hurtmore / Charterhouse', 9, -542, 1418],
    ['Catteshall mini-roundabout', 10, 595, -30],
    ['Shackstead / Busbridge', 11, -342, -785],
    ['Ockford Ridge', 12, -1100, -500],
    ['South Brighton Road', 13, 650, -850],
  ];

  for (const [name, seed, x, y] of places) {
    it(`flows for ten minutes with no jams or collisions at ${name}`, () => {
      const found = trial(seed, 600, new Bystander(x, y));
      expectSafe(found);
      expect(found.hardest).toBeGreaterThan(-4.5);
      expect(found.longest).toBeLessThan(75);
      expect(found.moving).toBeGreaterThan(2);
    }, 30_000);
  }

  const drivers = [
    { name: 'drives round', seed: 11, at: [180, -10] as const, backwards: false, rests: false, top: 13 },
    { name: 'drives round slowly', seed: 12, at: [314, 225] as const, backwards: false, rests: false, top: 6 },
    { name: 'keeps stopping in the road', seed: 13, at: [250, 120] as const, backwards: false, rests: true, top: 11 },
    { name: 'keeps stopping in Farncombe', seed: 14, at: [598, 1000] as const, backwards: false, rests: true, top: 10 },
    { name: 'drives the wrong way', seed: 15, at: [314, 225] as const, backwards: true, rests: false, top: 8 },
    { name: 'drives the wrong way and stops', seed: 16, at: [490, 1210] as const, backwards: true, rests: true, top: 8 },
  ];
  for (const { name, seed, at, backwards, rests, top } of drivers) {
    it(`copes with a player who ${name}`, () => {
      const start = roadNear(at[0], at[1]).id;
      const found = trial(seed, 240, new Stand(seeded(seed + 100), start, backwards, rests, top));
      expectSafe(found);
      expect(found.near).toBeGreaterThan(5);
      expect(found.moving).toBeGreaterThan(3);
    }, 20_000);
  }

  it('populates traffic immediately after jumping anywhere on the map, with nothing appearing in sight afterwards', () => {
    const spots = [
      { x: 180, y: -10 },
      { x: 250, y: 2100 },
      { x: -696, y: -539 },
      { x: 576, y: -11 },
    ];
    const makePlayer = (x: number, y: number): Player => ({ x, y, heading: 0, halfLength: 2.52, halfWidth: 0.98, vx: 0, vy: 0 });
    const traffic = new Traffic(roads, ground, { count: 22, shapes, random: seeded(42) }, makePlayer(spots[0]!.x, spots[0]!.y));

    for (const spot of spots.slice(1)) {
      const player = makePlayer(spot.x, spot.y);
      const camera = { x: spot.x - 8, y: spot.y };
      traffic.reset(player, camera);
      const near = traffic.cars.filter((c) => Math.hypot(c.x - spot.x, c.y - spot.y) < 420);
      expect(near.length).toBeGreaterThan(6);

      const known = new Set(traffic.cars);
      const appeared: string[] = [];
      for (let t = 0; t < 60; t += DT) {
        traffic.update(DT, player, camera);
        for (const car of traffic.cars) {
          if (!known.has(car)) {
            if (traffic.inSight(car)) appeared.push(`car ${car.id} appeared in sight at ${t.toFixed(1)}s`);
            known.add(car);
          }
        }
        for (const car of [...known]) if (!traffic.cars.includes(car)) known.delete(car);
      }
      expect(appeared).toEqual([]);
    }
  });

  it('costs under 1 ms per frame with 25 cars across the whole town', () => {
    const player: Player = { x: 314, y: 225, heading: 0, halfLength: 2.52, halfWidth: 0.98, vx: 0, vy: 0 };
    const traffic = new Traffic(roads, ground, { count: 25, shapes, random: seeded(77) }, player);
    // Warm up JIT and lazy path caches for the area.
    for (let i = 0; i < 60; i++) traffic.update(DT, player, player);
    const frames = 600;
    const t0 = performance.now();
    for (let i = 0; i < frames; i++) traffic.update(DT, player, player);
    const msPerFrame = (performance.now() - t0) / frames;
    expect(msPerFrame).toBeLessThan(1.0);
  });

  it('runs buses strictly on bus-safe main roads and gives realistic speeds and variety', () => {
    const player: Player = { x: 400, y: 483, heading: 0, halfLength: 2.52, halfWidth: 0.98, vx: 0, vy: 0 };
    const traffic = new Traffic(roads, ground, { count: 25, shapes, random: seeded(99) }, player);
    let sawBus = false;
    let sawVan = false;
    for (let t = 0; t < 180; t += DT) {
      traffic.update(DT, player, player);
      for (const car of traffic.cars) {
        if (car.isBus) {
          sawBus = true;
          expect(car.path.bus, `bus ${car.id} entered non-bus path ${car.path.id}`).toBe(true);
        }
        if (car.shape.kind === 'van') sawVan = true;
      }
    }
    expect(sawBus).toBe(true);
    expect(sawVan).toBe(true);
    // Main roads carry higher flow weight than residential streets.
    const mainMax = Math.max(...roads.paths.filter((p) => p.kind === 'road').map((p) => p.weight));
    const quietMin = Math.min(...roads.paths.filter((p) => p.kind === 'road').map((p) => p.weight));
    expect(mainMax).toBeGreaterThan(quietMin * 4);
  });

  /** The player's car standing somewhere along a path. */
  const parked = (path: number, s: number, facing: 1 | -1 = 1, left = 0): Player => {
    const { x, y, angle } = roads.path(path).at(s, point());
    return { x: x - left * Math.sin(angle), y: y + left * Math.cos(angle), heading: facing > 0 ? angle : angle + Math.PI, halfLength: 2.52, halfWidth: 0.98, vx: 0, vy: 0 };
  };
  const insideLoop = (p: (typeof roads.paths)[number]) => {
    const mid = p.at(p.length / 2, point());
    return withinBuiltLoop(mid.x, mid.y);
  };
  const wideRoad = roads.paths.find((p) => p.kind === 'road' && !p.town && p.length > 180 && insideLoop(p) && p.crossings.every((c) => c.start > p.length - 30) && p.leadsOff === undefined)!;
  const narrow = roads.paths.filter((p) => p.kind === 'road' && p.leadsOff === undefined && insideLoop(p)).flatMap((p) => p.crossings.map((c) => ({ path: p, c }))).find(({ path, c }) => c.start > 35 && c.end - c.start > 55 && c.end < path.length)!;

  it('stops behind a car in the road, and goes round it when there is room', () => {
    const player = parked(wideRoad.id, 110);
    const traffic = new Traffic(roads, ground, { count: 22, shapes: carShapes, random: seeded(5) }, player);
    let closest = Infinity;
    let passed = 0;
    for (let t = 0; t < 240; t += DT) {
      traffic.update(DT, player, player);
      for (const car of traffic.cars) {
        expect(touching(car, player)).toBe(false);
        if (car.path !== wideRoad) continue;
        if (car.s < 110 && car.v < 0.05) closest = Math.min(closest, 110 - car.s);
        if (car.shifts.length && car.s > 114) passed++;
      }
    }
    expect(closest).toBeGreaterThan(5);
    expect(closest).toBeLessThan(13);
    expect(passed).toBeGreaterThan(0);
  });

  it('clears by itself once a player who blocked a narrow road has gone', () => {
    const { path, c } = narrow;
    const player = parked(path.id, (c.start + c.end) / 2);
    const away = { ...player, x: player.x + 400 };
    const traffic = new Traffic(roads, ground, { count: 22, shapes: carShapes, random: seeded(6) }, player);
    // Watched from the same place throughout, so that nothing can be tidied away unseen.
    for (let t = 0; t < 120; t += DT) traffic.update(DT, player, player);
    for (let t = 0; t < 120; t += DT) traffic.update(DT, away, player);
    for (const car of traffic.cars) expect(car.waiting, `car ${car.id} on ${car.path.id} at ${car.s}`).toBeLessThan(60);
  });

  it('backs out of a narrow part for a player who comes at it head on', () => {
    const { path, c } = narrow;
    let player = parked(path.id, (c.start + c.end) / 2);
    player = { ...player, x: player.x + 200 };
    const traffic = new Traffic(roads, ground, { count: 26, shapes: carShapes, random: seeded(8) }, player);
    let met: TrafficCar | undefined;
    for (let t = 0; t < 400 && !met; t += DT) {
      traffic.update(DT, player, player);
      met = traffic.cars.find((car) => car.path === path && car.v > 2 && car.s > c.start + 12 && car.s < c.end - 45);
    }
    if (!met) throw new Error('Nobody came');
    player = parked(path.id, met.s + 30, -1);
    let out = false;
    for (let t = 0; t < 120 && !out; t += DT) {
      traffic.update(DT, player, player);
      expect(touching(met, player)).toBe(false);
      out = met.path !== path || met.s < c.start;
    }
    expect(out).toBe(true);
  });

  it('is knocked aside by the player, and then carries on', () => {
    const start = parked(wideRoad.id, 60);
    const traffic = new Traffic(roads, ground, { count: 1, shapes: carShapes, random: seeded(9) }, start);
    let car = traffic.cars[0]!;
    // Ensure the car is well inside the built ground with room behind it for the player's run-up.
    for (let tries = 0; tries < 20 && (car.s < 12 || !withinBuiltLoop(car.x, car.y)); tries++) {
      traffic.reset(start);
      car = traffic.cars[0]!;
    }
    // Put the car just ahead of a player who is going much faster.
    const place = roads.path(car.path.id).at(car.s - 8, point());
    const player = new Vehicle(EX90, ground, { x: place.x, y: place.y, heading: place.angle });
    player.forward = 22;
    let hit = 0;
    let moved = 0;
    const before = { x: car.x, y: car.y };
    for (let t = 0; t < 40; t += DT) {
      const body = { x: player.x, y: player.y, heading: player.heading, halfLength: 2.52, halfWidth: 0.98, vx: player.forward * Math.cos(player.heading), vy: player.forward * Math.sin(player.heading) };
      traffic.update(DT, body, body);
      player.obstacles = traffic.cars;
      const speed = player.forward;
      player.update(DT, { throttle: 0, brake: t > 1 && player.forward > 0.5 ? 1 : 0, steer: 0, handbrake: t > 1 });
      if (player.impact > 0.5 && !hit) {
        hit = t;
        expect(player.forward).toBeLessThan(speed - 1);
      }
      player.impact = 0;
      if (hit && t < hit + 2) moved = Math.hypot(car.x - before.x, car.y - before.y);
      if (hit && t > hit + 1 && t < hit + 1 + DT) expect(car.signal).toBe('hazards');
    }
    expect(hit).toBeGreaterThan(0);
    expect(moved).toBeGreaterThan(1);
    expect(['driving', 'stranded']).toContain(car.mode.kind);
  });
});
