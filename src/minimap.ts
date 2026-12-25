import type { Vehicle } from './car/vehicle';
import type { MapData } from './world/roadmap';

/** Metres from the car to the edge of the map. */
const REACH = 190;

/** A round map that turns with the car, with the main roads picked out. */
export class Minimap {
  private readonly context: CanvasRenderingContext2D;
  private readonly size: number;
  private readonly roads: { path: Path2D; width: number; colour: string }[];
  private heading: number | undefined;

  constructor(canvas: HTMLCanvasElement, data: MapData) {
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Could not draw the map');
    this.context = context;
    this.size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
    canvas.width = canvas.height = this.size;
    const trace = (lines: Iterable<readonly (readonly [number, number])[]>) => {
      const path = new Path2D();
      for (const line of lines) line.forEach(([x, y], i) => (i ? path.lineTo(x, -y) : path.moveTo(x, -y)));
      return path;
    };
    const [lanes, streets, main] = (['lane', 'street', 'main'] as const).map((kind) => trace(data.roads.filter((r) => r.kind === kind).map((r) => r.line))) as [Path2D, Path2D, Path2D];
    this.roads = [{ path: lanes, width: 4, colour: '#ffffff40' }, { path: streets, width: 7, colour: '#ffffff99' }, { path: main, width: 13, colour: '#10151c' }, { path: main, width: 8, colour: '#8fb8ec' }];
  }

  update(vehicle: Vehicle, dt: number): void {
    const c = this.context;
    const delta = this.heading === undefined ? 0 : Math.atan2(Math.sin(vehicle.heading - this.heading), Math.cos(vehicle.heading - this.heading));
    this.heading = this.heading === undefined ? vehicle.heading : this.heading + delta * (1 - Math.exp(-dt * 4));
    const half = this.size / 2;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, this.size, this.size);
    c.save();
    c.beginPath();
    c.arc(half, half, half - 1, 0, 7);
    c.fillStyle = '#10151c99';
    c.fill();
    c.clip();
    c.translate(half, half * 1.25);
    c.scale(half / REACH, half / REACH);
    c.rotate(this.heading - Math.PI / 2);
    c.translate(-vehicle.x, vehicle.y);
    c.lineCap = c.lineJoin = 'round';
    for (const { path, width, colour } of this.roads) {
      c.lineWidth = width;
      c.strokeStyle = colour;
      c.stroke(path);
    }
    c.restore();
    c.translate(half, half * 1.25);
    c.rotate(this.heading - vehicle.heading);
    const s = this.size * 0.05;
    c.beginPath();
    c.moveTo(0, -s * 1.3);
    c.lineTo(s * 0.85, s);
    c.lineTo(0, s * 0.5);
    c.lineTo(-s * 0.85, s);
    c.closePath();
    c.fillStyle = '#fff';
    c.fill();
  }
}
