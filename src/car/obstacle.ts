/** A rectangle on the ground, by its middle. Heading is anticlockwise from east. */
export interface Box {
  readonly x: number;
  readonly y: number;
  readonly heading: number;
  readonly halfLength: number;
  readonly halfWidth: number;
}

/** Something solid that can move and be knocked about, such as another car. */
export interface MovingObstacle extends Box {
  /** Velocity in the world's axes, and spin anticlockwise. */
  readonly vx: number;
  readonly vy: number;
  readonly spin: number;
  /** Infinite if there's no moving it. */
  readonly mass: number;
  readonly inertia: number;
  /** Takes an impulse, in newton seconds, at a point in the world. */
  hit(ix: number, iy: number, x: number, y: number): void;
}

/** Whether two boxes come within `sideways` and `endways` of each other, measured along the first one's axes. */
export function touching(a: Box, b: Box, sideways = 0, endways = 0): boolean {
  const [dx, dy] = [b.x - a.x, b.y - a.y];
  const [ca, sa, cb, sb] = [Math.cos(a.heading), Math.sin(a.heading), Math.cos(b.heading), Math.sin(b.heading)];
  const [la, wa] = [a.halfLength + endways, a.halfWidth + sideways];
  const along = Math.abs(ca * cb + sa * sb);
  const across = Math.abs(ca * sb - sa * cb);
  return Math.abs(dx * ca + dy * sa) < la + b.halfLength * along + b.halfWidth * across
    && Math.abs(dy * ca - dx * sa) < wa + b.halfLength * across + b.halfWidth * along
    && Math.abs(dx * cb + dy * sb) < b.halfLength + la * along + wa * across
    && Math.abs(dy * cb - dx * sb) < b.halfWidth + la * across + wa * along;
}

/** Whether a line from (x1, y1) to (x2, y2) comes within `margin` of a box. */
export function crosses(box: Box, x1: number, y1: number, x2: number, y2: number, margin = 0): boolean {
  const line = { x: (x1 + x2) / 2, y: (y1 + y2) / 2, heading: Math.atan2(y2 - y1, x2 - x1), halfLength: Math.hypot(x2 - x1, y2 - y1) / 2, halfWidth: 0 };
  return touching(box, line, margin, margin);
}
