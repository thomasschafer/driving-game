import { describe, expect, it } from 'vitest';
import { Ground, type GroundMeta } from '../world/ground';
import { EX90 } from './spec';
import { type Controls, Vehicle } from './vehicle';

const coast: Controls = { throttle: 0, brake: 0, steer: 0, handbrake: false };

function flat(walls: GroundMeta['walls'] = [], slope = 0): Ground {
  const cols = 400;
  const heights = new Uint16Array(cols * cols);
  for (let r = 0; r < cols; r++) for (let c = 0; c < cols; c++) heights[r * cols + c] = 20000 + c * 5 * slope * 1000;
  return new Ground({ x0: -1000, y0: -1000, cell: 5, cols, rows: cols, zMin: 0, zScale: 0.001, kerb: { height: 0, cell: 1000, cols: 3, rows: 3 }, walls, routes: {}, map: [], spawn: { x: 0, y: 0, heading: 0 } }, heights, new Uint8Array(9));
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

  it('rests level at its design height', () => {
    const car = new Vehicle(EX90, flat(), start);
    drive(car, 2, {});
    expect(car.z).toBeCloseTo(20, 1);
    expect(Math.abs(car.pitch)).toBeLessThan(0.002);
    expect(car.wheels.reduce((sum, w) => sum + w.load, 0)).toBeCloseTo(EX90.mass * 9.81, -3);
  });
});
