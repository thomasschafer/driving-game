import { describe, expect, it } from 'vitest';
import { EX90 } from '../car/spec';
import { Vehicle } from '../car/vehicle';
import type { Player } from '../traffic/simulation';
import { ground, json, meta, places } from '../world/testing';
import { seeded } from './random';
import { boxSignedDistance, Crowd, PERSON_RADIUS } from './simulation';
import type { PeopleData } from './types';

const peopleData = json<PeopleData>('people.json');

function playerFromVehicle(vehicle: Vehicle): Player {
  const { spec, x, y, heading, forward, lateral } = vehicle;
  const [c, s] = [Math.cos(heading), Math.sin(heading)];
  const middle = spec.cgToFront - spec.wheelbase / 2;
  return {
    x: x + middle * c,
    y: y + middle * s,
    heading,
    halfLength: spec.length / 2,
    halfWidth: spec.width / 2,
    vx: forward * c - lateral * s,
    vy: forward * s + lateral * c,
  };
}

describe('pedestrian simulation', () => {
  it('keeps every pedestrian on the pavement over 15 seconds on the busy High Street', () => {
    const focus = meta.spawn;
    const crowd = new Crowd(peopleData, places, ground, { count: 60, range: 120, random: seeded(7) }, focus);
    expect(crowd.people.length).toBeGreaterThanOrEqual(40);

    const idlePlayer: Player = {
      x: focus.x,
      y: focus.y,
      heading: focus.heading,
      halfLength: EX90.length / 2,
      halfWidth: EX90.width / 2,
      vx: 0,
      vy: 0,
    };

    const initialPos = new Map(crowd.people.map((p) => [p.id, { x: p.x, y: p.y }]));
    const walkersBefore = crowd.people.filter((p) => p.activity === 'walk');
    const standersBefore = crowd.people.filter((p) => p.activity === 'stand');
    expect(walkersBefore.length).toBeGreaterThan(15);
    expect(standersBefore.length).toBeGreaterThan(5);

    for (let step = 0; step < 300; step++) {
      crowd.update(1 / 20, idlePlayer, focus);
      for (const p of crowd.people) {
        expect(ground.paved(p.x, p.y), `person ${p.id} stepped off pavement at (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`).toBe(true);
      }
    }

    // Walkers actually walked meaningful distances along the High Street.
    let walkedCount = 0;
    for (const p of crowd.people) {
      const start = initialPos.get(p.id);
      if (start && p.activity === 'walk' && Math.hypot(p.x - start.x, p.y - start.y) > 4.0) {
        walkedCount++;
      }
    }
    expect(walkedCount).toBeGreaterThan(10);
  });

  it('ties gait cycle phase directly to ground distance walked so feet do not slide', () => {
    const focus = meta.spawn;
    const crowd = new Crowd(peopleData, places, ground, { count: 25, range: 120, random: seeded(13) }, focus);
    const farPlayer: Player = { x: focus.x + 200, y: focus.y + 200, heading: 0, halfLength: 2.5, halfWidth: 1, vx: 0, vy: 0 };

    const walker = crowd.people.find((p) => p.activity === 'walk');
    expect(walker).toBeDefined();
    if (!walker) return;

    const prevX = walker.x;
    const prevY = walker.y;
    const prevPhase = walker.walkPhase;
    crowd.update(1 / 30, farPlayer, focus);
    const moved = Math.hypot(walker.x - prevX, walker.y - prevY);
    expect(moved).toBeGreaterThan(0.01);
    const phaseDelta = (walker.walkPhase - prevPhase + 1) % 1;
    expect(phaseDelta).toBeCloseTo(moved / walker.stride, 4);
  });

  it('keeps pedestrians separated so they avoid walking through each other', () => {
    const focus = meta.spawn;
    const crowd = new Crowd(peopleData, places, ground, { count: 60, range: 120, random: seeded(21) }, focus);
    const farPlayer: Player = { x: focus.x + 200, y: focus.y + 200, heading: 0, halfLength: 2.5, halfWidth: 1, vx: 0, vy: 0 };

    let minGapSeen = Infinity;
    for (let step = 0; step < 240; step++) {
      crowd.update(1 / 20, farPlayer, focus);
      const list = crowd.people;
      for (let i = 0; i < list.length; i++) {
        for (let j = i + 1; j < list.length; j++) {
          const d = Math.hypot(list[i]!.x - list[j]!.x, list[i]!.y - list[j]!.y);
          if (d < minGapSeen) minGapSeen = d;
        }
      }
    }
    expect(minGapSeen).toBeGreaterThan(0.45);
  });

  /** Drives the real car straight at whoever is nearest, checking all the while that it never goes through anybody. */
  const charge = (seed: number) => {
    const focus = meta.spawn;
    const crowd = new Crowd(peopleData, places, ground, { count: 60, range: 120, random: seeded(seed) }, focus);
    // Pick a pedestrian near the High Street spawn and drive the real EX90 directly toward them!
    const target = [...crowd.people].sort((a, b) => Math.hypot(a.x - focus.x, a.y - focus.y) - Math.hypot(b.x - focus.x, b.y - focus.y))[0]!;

    // Start the car 7 m away on the road, aimed squarely at this pedestrian.
    const toRoad = Math.atan2(focus.y - target.y, focus.x - target.x);
    const startX = target.x + Math.cos(toRoad) * 6.5;
    const startY = target.y + Math.sin(toRoad) * 6.5;
    const heading = Math.atan2(target.y - startY, target.x - startX);
    const car = new Vehicle(EX90, ground, { x: startX, y: startY, heading });

    const startTargetX = target.x;
    const startTargetY = target.y;
    let dodged = false;

    for (let step = 0; step < 240; step++) {
      const player = playerFromVehicle(car);
      crowd.update(1 / 60, player, focus);
      if (target.dodging) dodged = true;

      car.obstacles = crowd.obstaclesNear(car.x, car.y, 12);
      car.update(1 / 60, { throttle: 0.35, brake: 0, steer: 0, handbrake: false });

      const afterPlayer = playerFromVehicle(car);
      for (const p of crowd.people) {
        expect(ground.paved(p.x, p.y)).toBe(true);
        const signed = boxSignedDistance(afterPlayer, p.x, p.y).gap;
        // The car body must never pass through a pedestrian!
        expect(signed, `car overlapped person ${p.id} (gap=${signed.toFixed(3)})`).toBeGreaterThan(-0.08);
      }
    }

    const moved = Math.hypot(target.x - startTargetX, target.y - startTargetY);
    return { crowd, focus, heading, dodged, moved };
  };

  it('makes pedestrians step out of the way of an approaching car', () => {
    const runs = Array.from({ length: 12 }, (_, i) => charge(90 + i));
    expect(runs.filter((r) => r.dodged).length).toBeGreaterThanOrEqual(11);
    // Now and then somebody has a wall at their back, and the car stops against them.
    expect(runs.filter((r) => r.moved > 0.7).length).toBeGreaterThanOrEqual(9);
    expect(runs.reduce((sum, r) => sum + r.moved, 0) / runs.length).toBeGreaterThan(2);
  });

  it('stops the car against someone who cannot get clear', () => {
    const { crowd, focus, heading } = charge(99);
    // Also test a cornered pedestrian directly ahead of the bumper: car stops like against a wall!
    const trapped = [...crowd.people].sort((a, b) => Math.hypot(a.x - focus.x, a.y - focus.y) - Math.hypot(b.x - focus.x, b.y - focus.y))[0]!;
    const bumperDist = EX90.length / 2 + PERSON_RADIUS + 1.2;
    const car2 = new Vehicle(EX90, ground, {
      x: trapped.x - Math.cos(heading) * bumperDist,
      y: trapped.y - Math.sin(heading) * bumperDist,
      heading,
    });
    const obstacle = crowd.obstaclesNear(trapped.x, trapped.y, 1).find((o) => Math.hypot(o.x - trapped.x, o.y - trapped.y) < 0.05)!;
    expect(obstacle).toBeDefined();
    car2.obstacles = [obstacle];

    for (let step = 0; step < 180; step++) {
      car2.update(1 / 60, { throttle: 0.4, brake: 0, steer: 0, handbrake: false });
      const box = playerFromVehicle(car2);
      const gap = boxSignedDistance(box, obstacle.x, obstacle.y).gap;
      expect(gap).toBeGreaterThan(PERSON_RADIUS * 0.5);
    }
    expect(Math.abs(car2.forward)).toBeLessThan(1.0);
  });

  it('only brings people in behind the camera or far away', () => {
    const start = meta.spawn;
    const route = meta.routes.town!;
    const crowd = new Crowd(peopleData, places, ground, { count: 60, range: 120, random: seeded(3) }, start);
    const far: Player = { x: start.x + 500, y: start.y + 500, heading: 0, halfLength: 2.5, halfWidth: 1, vx: 0, vy: 0 };
    let known = new Set(crowd.people.map((p) => p.id));
    let arrivals = 0;
    // Along the High Street at 11 m/s, looking ahead.
    const from = route.findIndex(([x, y]) => Math.hypot(x - start.x, y - start.y) < 15);
    expect(from).toBeGreaterThan(-1);
    for (let i = from; i < route.length - 1; i++) {
      const [[ax, ay], [bx, by]] = [route[i]!, route[i + 1]!];
      const [length, heading] = [Math.hypot(bx - ax, by - ay), Math.atan2(by - ay, bx - ax)];
      for (let s = 0; s < length; s += 1.1) {
        const viewer = { x: ax + Math.cos(heading) * s, y: ay + Math.sin(heading) * s, heading };
        crowd.update(0.1, far, viewer);
        for (const p of crowd.people) {
          if (known.has(p.id)) continue;
          arrivals++;
          const [dx, dy] = [p.x - viewer.x, p.y - viewer.y];
          const ahead = dx * Math.cos(heading) + dy * Math.sin(heading);
          expect(ahead < 1 || Math.hypot(dx, dy) > 80, `someone appeared ${ahead.toFixed(0)} m ahead`).toBe(true);
        }
        known = new Set(crowd.people.map((p) => p.id));
      }
    }
    expect(arrivals).toBeGreaterThan(5);
  });

  it('populates the High Street densely and rural stretches sparsely', () => {
    const highStreet = meta.spawn;
    const nightingalePts = meta.routes.nightingale!;
    const ruralPt = nightingalePts[Math.floor(nightingalePts.length / 2)]!;
    const busy = new Crowd(peopleData, places, ground, { count: 60, range: 120, random: seeded(5) }, highStreet);
    const sparse = new Crowd(peopleData, places, ground, { count: 60, range: 120, random: seeded(5) }, { x: ruralPt[0], y: ruralPt[1] });
    expect(busy.people.length).toBeGreaterThan(sparse.people.length * 2);
  });
});
