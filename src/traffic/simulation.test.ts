import { describe, expect, it } from 'vitest';
import { EX90 } from '../car/spec';
import { crosses, touching } from '../car/obstacle';
import { Vehicle } from '../car/vehicle';
import { ground, meta } from '../world/testing';
import type { TrafficCar } from './car';
import { type Point, wrap } from './roads';
import { Bystander, type Findings, roads, seeded, shapes, Stand, trial } from './trial';
import { type Player, Traffic } from './simulation';

const point = (): Point => ({ x: 0, y: 0, angle: 0, bend: 0 });
const DT = 1 / 30;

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
    const wide = { halfLength: Math.max(...shapes.map((s) => (s.front + s.back) / 2)), halfWidth: Math.max(...shapes.map((s) => s.half)) };
    const wrong: string[] = [];
    const p = point();
    const within = (x: number, y: number) => x > meta.x0 + 3 && y > meta.y0 + 3 && x < meta.x0 + (meta.cols - 2) * meta.cell && y < meta.y0 + (meta.rows - 2) * meta.cell;
    for (const { path, s } of roads.spots) {
      roads.path(path).at(s, p);
      const [c, n] = [Math.cos(p.angle), Math.sin(p.angle)];
      const box = { x: p.x + 1.42 * c, y: p.y + 1.42 * n, heading: p.angle, ...wide };
      if (!within(box.x, box.y)) continue;
      for (const [x1, y1, x2, y2] of ground.wallsNear(box.x, box.y)) if (crosses(box, x1, y1, x2, y2)) wrong.push(`path ${path} hits something at ${s} m (${box.x.toFixed(1)}, ${box.y.toFixed(1)})`);
      for (const along of [-1, 1]) for (const across of [-1, 1]) {
        const [a, b] = [along * wide.halfLength, across * (wide.halfWidth - 0.4)];
        if (ground.paved(box.x + a * c - b * n, box.y + a * n + b * c)) wrong.push(`path ${path} is on the pavement at ${s} m (${box.x.toFixed(1)}, ${box.y.toFixed(1)})`);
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

  it('run one way along the High Street and up from it to Bridge Road', () => {
    const p = point();
    for (const [from, to, way] of [[230, 600, 1], [20, 170, -1]] as const) {
      const route = meta.routes.town!;
      let along = 0;
      for (let i = 1; i < route.length; i++) {
        const [[ax, ay], [bx, by]] = [route[i - 1]!, route[i]!];
        const length = Math.hypot(bx - ax, by - ay);
        if (along > from && along + length < to && length > 4) {
          const near = [...roads.near((ax + bx) / 2, (ay + by) / 2)].filter((s) => roads.path(s.path).kind === 'road');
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
});

describe('traffic', () => {
  it('flows by itself, gently and with no jams', () => {
    for (const [seed, x, y] of [[1, 180, -10], [2, 314, 225], [3, 598, 1000]] as const) {
      const found = trial(seed, 300, new Bystander(x, y));
      expectSafe(found);
      expect(found.hardest).toBeGreaterThan(-4.5);
      expect(found.longest).toBeLessThan(75);
      expect(found.moving).toBeGreaterThan(4);
    }
  });

  const drivers = [
    { name: 'drives round', seed: 11, start: 16, backwards: false, rests: false, top: 13 },
    { name: 'drives round slowly', seed: 12, start: 25, backwards: false, rests: false, top: 6 },
    { name: 'keeps stopping in the road', seed: 13, start: 6, backwards: false, rests: true, top: 11 },
    { name: 'keeps stopping in Farncombe', seed: 14, start: 13, backwards: false, rests: true, top: 10 },
    { name: 'drives the wrong way', seed: 15, start: 25, backwards: true, rests: false, top: 8 },
    { name: 'drives the wrong way and stops', seed: 16, start: 18, backwards: true, rests: true, top: 8 },
  ];
  for (const { name, seed, start, backwards, rests, top } of drivers) {
    it(`copes with a player who ${name}`, () => {
      const found = trial(seed, 240, new Stand(seeded(seed + 100), start, backwards, rests, top));
      expectSafe(found);
      expect(found.near).toBeGreaterThan(5);
      expect(found.moving).toBeGreaterThan(3);
    });
  }

  /** The player's car standing somewhere along a path. */
  const parked = (path: number, s: number, facing: 1 | -1 = 1, left = 0): Player => {
    const { x, y, angle } = roads.path(path).at(s, point());
    return { x: x - left * Math.sin(angle), y: y + left * Math.cos(angle), heading: facing > 0 ? angle : angle + Math.PI, halfLength: 2.52, halfWidth: 0.98, vx: 0, vy: 0 };
  };
  const wideRoad = roads.paths.find((p) => p.kind === 'road' && !p.town && p.length > 200 && p.crossings.every((c) => c.start > p.length - 30) && p.leadsOff === undefined)!;
  const narrow = roads.paths.filter((p) => p.kind === 'road' && p.leadsOff === undefined).flatMap((p) => p.crossings.map((c) => ({ path: p, c }))).find(({ path, c }) => c.start > 40 && c.end - c.start > 60 && c.end < path.length)!;

  it('stops behind a car in the road, and goes round it when there is room', () => {
    const player = parked(wideRoad.id, 120);
    const traffic = new Traffic(roads, ground, { count: 22, shapes, random: seeded(5) }, player);
    let closest = Infinity;
    let passed = 0;
    for (let t = 0; t < 240; t += DT) {
      traffic.update(DT, player, player);
      for (const car of traffic.cars) {
        expect(touching(car, player)).toBe(false);
        if (car.path !== wideRoad) continue;
        if (car.s < 120 && car.v < 0.05) closest = Math.min(closest, 120 - car.s);
        if (car.shifts.length && car.s > 124) passed++;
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
    const traffic = new Traffic(roads, ground, { count: 22, shapes, random: seeded(6) }, player);
    // Watched from the same place throughout, so that nothing can be tidied away unseen.
    for (let t = 0; t < 120; t += DT) traffic.update(DT, player, player);
    for (let t = 0; t < 120; t += DT) traffic.update(DT, away, player);
    for (const car of traffic.cars) expect(car.waiting, `car ${car.id} on ${car.path.id} at ${car.s}`).toBeLessThan(60);
  });

  it('backs out of a narrow part for a player who comes at it head on', () => {
    const { path, c } = narrow;
    let player = parked(path.id, (c.start + c.end) / 2);
    player = { ...player, x: player.x + 200 };
    const traffic = new Traffic(roads, ground, { count: 26, shapes, random: seeded(8) }, player);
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
    const traffic = new Traffic(roads, ground, { count: 1, shapes, random: seeded(9) }, { ...start, x: start.x + 300 });
    const car = traffic.cars[0]!;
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
