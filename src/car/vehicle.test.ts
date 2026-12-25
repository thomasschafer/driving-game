import { describe, expect, it } from 'vitest';
import { Ground, type TileFacts } from '../world/ground';
import type { MovingObstacle } from './obstacle';
import { EX90 } from './spec';
import { type Controls, Vehicle } from './vehicle';

const coast: Controls = { throttle: 0, brake: 0, steer: 0, handbrake: false };

/** Level ground 20 m up, or a slope rising to the east through that, for a kilometre each way. */
function flat(walls: TileFacts['walls'] = [], slope = 0, setts = false): Ground {
  const [tile, cell, scale] = [1024, 16, 0.001];
  const side = tile / cell + 1;
  const tiles = [[-1, -1], [0, -1], [-1, 0], [0, 0]] as const;
  const ground = new Ground({ tile, tiles, heights: { cell, scale }, kerb: { cell: 512, height: 0 }, spawn: { x: 0, y: 0, heading: 0 }, routes: {}, cars: [] });
  for (const at of tiles) {
    const heights = Uint16Array.from({ length: side * side }, (_, k) => ((k % side) * cell * slope) / scale);
    // Three points to a side makes nine bits, so two bytes for the pavement, of which there's none, and two for the setts.
    const bytes = new Uint8Array(heights.byteLength + 4);
    bytes.set(new Uint8Array(heights.buffer));
    if (setts) bytes.fill(255, heights.byteLength + 2);
    ground.add(at, { z: 20 + at[0] * tile * slope, walls }, bytes.buffer);
  }
  return ground;
}

function drive(car: Vehicle, seconds: number, controls: Partial<Controls>, until?: () => boolean): number {
  for (let t = 0; t < seconds; t += 1 / 60) {
    car.update(1 / 60, { ...coast, ...controls });
    if (until?.()) return t;
  }
  return seconds;
}

const start = { x: 0, y: 0, heading: 0 };

describe('EX90 dynamics', () => {
  it('reaches 62 mph in about the time the real car takes', () => {
    const car = new Vehicle(EX90, flat(), start);
    const t = drive(car, 20, { throttle: 1 }, () => car.forward >= 27.78);
    expect(t).toBeGreaterThan(4.8);
    expect(t).toBeLessThan(6.6);
  });

  it('stops from 62 mph in 34 to 45 m', () => {
    const car = new Vehicle(EX90, flat(), start);
    car.forward = 27.78;
    drive(car, 10, { brake: 1 }, () => car.forward < 0.2);
    expect(car.x).toBeGreaterThan(34);
    expect(car.x).toBeLessThan(45);
  });

  it('corners below its grip limit, leaning outwards', () => {
    const car = new Vehicle(EX90, flat(), start);
    car.forward = 15;
    drive(car, 2.5, { steer: 1, throttle: 0.25 });
    const g = (car.forward * car.yawRate) / 9.81;
    expect(g).toBeGreaterThan(0.6);
    expect(g).toBeLessThan(1.02);
    expect(car.roll).toBeGreaterThan(0.015);
    expect(car.roll).toBeLessThan(0.09);
  });

  it('shakes more on setts than on tarmac, but only a little', () => {
    const shake = (cobbled: boolean) => {
      const car = new Vehicle(EX90, flat([], 0, cobbled), start);
      car.forward = 11;
      let moved = 0;
      drive(car, 6, { throttle: 0.12 }, () => {
        const before = car.z;
        car.update(1 / 60, { ...coast, throttle: 0.12 });
        moved = Math.max(moved, Math.abs(car.z - before) * 60);
        return false;
      });
      return moved;
    };
    const [tarmac, setts] = [shake(false), shake(true)];
    expect(setts).toBeGreaterThan(tarmac * 1.5);
    expect(setts).toBeLessThan(0.12);
  });

  it('leans about 3 degrees in the hardest corner it can take', () => {
    const car = new Vehicle(EX90, flat(), start);
    car.forward = 15;
    drive(car, 2.5, { steer: 1, throttle: 0.25 });
    const g = (car.forward * car.yawRate) / 9.81;
    const degreesPerG = (car.roll * 180) / Math.PI / g;
    expect(degreesPerG).toBeGreaterThan(2);
    expect(degreesPerG).toBeLessThan(3.6);
  });

  it('takes its wheels with it when it leaves the ground, and lands on them', () => {
    const car = new Vehicle(EX90, flat(), start);
    car.z += 0.6;
    let lowest = Infinity;
    let airborne = 0;
    drive(car, 3, {}, () => {
      for (const wheel of car.wheels) expect(wheel.travel).toBeGreaterThanOrEqual(-EX90.suspension.droop);
      if (car.wheels.every((w) => w.load === 0)) airborne++;
      lowest = Math.min(lowest, car.z);
      return false;
    });
    // Half a metre takes a third of a second to fall.
    expect(airborne / 60).toBeGreaterThan(0.25);
    expect(airborne / 60).toBeLessThan(0.45);
    // It lands on its springs, not on the road, and settles.
    expect(lowest).toBeGreaterThan(20 - 0.2);
    expect(Math.abs(car.z - 20)).toBeLessThan(0.03);
  });

  it('dives under braking and squats under power', () => {
    const car = new Vehicle(EX90, flat(), start);
    drive(car, 1, { throttle: 1 });
    expect(car.pitch).toBeGreaterThan(0.004);
    drive(car, 0.6, { brake: 1 });
    expect(car.pitch).toBeLessThan(-0.004);
  });

  it('turns in a circle close to the real 11.8 m kerb to kerb', () => {
    const car = new Vehicle(EX90, flat(), start);
    let most = 0;
    drive(car, 25, { steer: 1, throttle: 0.08 }, () => ((most = Math.max(most, car.y)), car.heading > Math.PI * 2));
    expect(most).toBeGreaterThan(8);
    expect(most).toBeLessThan(13);
  });

  it('stays put when parked, even on a hill', () => {
    const car = new Vehicle(EX90, flat([], 0.05), start);
    drive(car, 5, {});
    expect(Math.abs(car.x)).toBeLessThan(0.05);
  });

  it('reverses when the brake is held at rest, and then drives forward again', () => {
    const car = new Vehicle(EX90, flat(), start);
    drive(car, 3, { brake: 1 });
    expect(car.forward).toBeLessThan(-1);
    drive(car, 4, { throttle: 0.5 });
    expect(car.forward).toBeGreaterThan(1);
  });

  it('is stopped by a wall without passing through it or bouncing far', () => {
    const car = new Vehicle(EX90, flat([[30, -50, 30, 50]]), start);
    car.forward = 13;
    drive(car, 4, {});
    expect(car.x + 2.5).toBeLessThan(30.3);
    expect(car.x).toBeGreaterThan(24);
    expect(car.impact).toBeGreaterThan(8);
  });

  /** A 1.4 t car that slides without friction. */
  const other = (x: number, y: number, vx = 0, mass = 1400) => {
    const car = {
      x, y, heading: 0, halfLength: 2.1, halfWidth: 0.9, vx, vy: 0, spin: 0, mass, inertia: mass === Infinity ? Infinity : 2400,
      hit(ix: number, iy: number, px: number, py: number) {
        car.vx += ix / car.mass;
        car.vy += iy / car.mass;
        car.spin += ((px - car.x) * iy - (py - car.y) * ix) / car.inertia;
      },
    };
    return car satisfies MovingObstacle;
  };
  /** Drives into another car, moving it along as the traffic does. */
  const ram = (speed: number, into: ReturnType<typeof other>, seconds = 1) => {
    const car = new Vehicle(EX90, flat(), start);
    car.forward = speed;
    car.obstacles = [into];
    drive(car, seconds, {}, () => {
      into.x += into.vx / 60;
      into.y += into.vy / 60;
      into.heading += into.spin / 60;
      return false;
    });
    return car;
  };

  it('shares its momentum with a car that it runs into', () => {
    const into = other(6, 0);
    const car = ram(12, into);
    expect(into.vx).toBeGreaterThan(6);
    expect(into.vx).toBeLessThan(11);
    expect(car.forward).toBeGreaterThan(5);
    expect(car.forward).toBeLessThan(into.vx);
    expect(car.impact).toBeGreaterThan(10);
    expect(into.x - car.x).toBeGreaterThan(2.5 + 2.1 - 0.1);
  });

  it('spins a car that it catches on the corner, and is turned itself', () => {
    const into = other(6, 1.3);
    const car = ram(12, into, 0.8);
    expect(Math.abs(into.spin)).toBeGreaterThan(0.2);
    expect(into.vy).toBeGreaterThan(0);
    expect(car.y).toBeLessThan(0);
  });

  it('barely notices a car going the same way at nearly the same speed', () => {
    const into = other(5.5, 0, 11);
    const car = ram(12, into);
    expect(car.impact).toBeLessThan(1.2);
    expect(car.forward).toBeGreaterThan(10);
  });

  it('is pushed along by a car that runs into it from behind', () => {
    const into = other(-6, 0, 8);
    const car = ram(0, into);
    expect(car.forward).toBeGreaterThan(1);
    expect(into.vx).toBeLessThan(6);
  });

  it('is stopped by a car that is wedged against something', () => {
    const car = ram(10, other(6, 0, 0, Infinity));
    expect(car.x).toBeLessThan(6 - 2.1 - 2.4);
  });

  it('rests level at its design height', () => {
    const car = new Vehicle(EX90, flat(), start);
    drive(car, 2, {});
    expect(car.z).toBeCloseTo(20, 1);
    expect(Math.abs(car.pitch)).toBeLessThan(0.002);
    expect(car.wheels.reduce((sum, w) => sum + w.load, 0)).toBeCloseTo(EX90.mass * 9.81, -3);
  });
});
