import { describe, expect, it } from 'vitest';
import { EX90 } from '../car/spec';
import { Vehicle } from '../car/vehicle';
import { type MapData, RoadMap } from './roadmap';
import { ground, meta, read } from './testing';

const map = new RoadMap(JSON.parse(read('map.json').toString()) as MapData);

describe('jumping to a road', () => {
  it('finds the road beside a point, whichever way you face unless it is one-way', () => {
    const small = new RoadMap({ roads: [{ name: 'Two Way', kind: 'street', line: [[0, 0], [100, 0]] }, { name: 'One Way', kind: 'main', oneway: true, line: [[0, 50], [100, 50]] }], rail: [], water: [], green: [], places: [] });
    expect(small.nearest(40, 5, Math.PI)).toMatchObject({ x: 40, y: 0, away: 5, road: { name: 'Two Way' } });
    expect(Math.cos(small.nearest(40, 5, Math.PI).heading)).toBeCloseTo(-1);
    expect(Math.cos(small.nearest(40, 45, Math.PI).heading)).toBeCloseTo(1);
  });

  it('puts the car somewhere it can stand still, all over the map', () => {
    const { roads } = map.data;
    for (let i = 0; i < roads.length; i += 3) {
      const [x, y] = roads[i]!.line[Math.floor(roads[i]!.line.length / 2)]!;
      const place = map.parkingFor(EX90, ground, x, y);
      const car = new Vehicle(EX90, ground, place);
      for (let t = 0; t < 30; t++) car.update(1 / 60, { throttle: 0, brake: 0, steer: 0, handbrake: false });
      expect(Math.hypot(car.x - place.x, car.y - place.y), `pushed off its place near ${x}, ${y}`).toBeLessThan(0.1);
    }
  });

  it('starts from the High Street', () => {
    expect(map.nearest(meta.spawn.x, meta.spawn.y).road.name).toBe('High Street');
  });
});
