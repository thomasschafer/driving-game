import type { Box, MovingObstacle } from '../car/obstacle';
import type { Player } from '../traffic/simulation';
import type { Ground } from '../world/ground';
import type { Outfit, PavementLane, PeopleData, Person, TreeTrunk } from './types';

/** Pedestrian body radius for personal space and wall-like car collision when trapped. */
export const PERSON_RADIUS = 0.30;
const WALL_CLEARANCE = 0.36;
const WALL_REPEL = 0.56;
const TREE_MARGIN = 0.32;
const PERSON_MIN_GAP = 0.62;
const PERSON_AVOID_RANGE = 1.45;
const KERB_PROBE = 0.24;
/** Distance from a car's outline at which a pedestrian starts stepping back. */
const CAR_ALERT_GAP = 2.4;
const DODGE_SPEED = 2.15;
const TREE_BUCKET = 12;

/** Where the player is looking from, and which way (anticlockwise from east). */
export interface Viewer {
  readonly x: number;
  readonly y: number;
  readonly heading: number;
}

export interface PeopleOptions {
  /** Target active pedestrian count within `range` metres of the camera. */
  readonly count: number;
  /** Active radius around the camera, in metres. */
  readonly range: number;
  /** Deterministic or Math.random generator in [0, 1). */
  readonly random: () => number;
}

// Muted, natural British summer palettes (linear RGB, balanced against sunlit brick and stone).
const TOPS: readonly (readonly [number, number, number])[] = [
  [0.36, 0.35, 0.32], // off-white / ecru
  [0.20, 0.27, 0.34], // pale chambray blue
  [0.05, 0.08, 0.16], // navy
  [0.14, 0.19, 0.13], // muted sage
  [0.27, 0.25, 0.20], // oatmeal / stone
  [0.18, 0.19, 0.20], // heather grey
  [0.24, 0.11, 0.12], // dusty rose / terracotta
  [0.14, 0.04, 0.06], // muted burgundy
  [0.11, 0.15, 0.12], // forest olive
  [0.30, 0.22, 0.12], // warm ochre / mustard
  [0.08, 0.09, 0.10], // soft charcoal
  [0.23, 0.28, 0.23], // pale celadon
];

const BOTTOMS: readonly (readonly [number, number, number])[] = [
  [0.04, 0.07, 0.14], // dark indigo denim
  [0.08, 0.13, 0.22], // mid-wash jeans
  [0.05, 0.055, 0.065], // charcoal / black jeans
  [0.21, 0.18, 0.13], // stone chinos
  [0.14, 0.13, 0.09], // khaki chinos
  [0.06, 0.08, 0.13], // navy trousers
  [0.10, 0.12, 0.09], // olive trousers
  [0.18, 0.15, 0.12], // warm sand
];

const DRESSES: readonly (readonly [number, number, number])[] = [
  [0.06, 0.10, 0.18], // navy summer dress
  [0.16, 0.22, 0.15], // sage green
  [0.25, 0.10, 0.11], // muted terracotta / berry
  [0.30, 0.27, 0.22], // linen cream
  [0.13, 0.17, 0.25], // slate blue
  [0.20, 0.08, 0.11], // plum / burgundy
  [0.28, 0.21, 0.12], // warm ochre
];

const OUTERS: readonly (readonly [number, number, number])[] = [
  [0.09, 0.12, 0.08], // olive field jacket / canvas bag
  [0.05, 0.07, 0.13], // navy light jacket / backpack
  [0.18, 0.15, 0.11], // stone / tan trench or leather tote
  [0.07, 0.07, 0.08], // charcoal / black rucksack
  [0.15, 0.09, 0.06], // warm brown leather bag
  [0.11, 0.14, 0.18], // slate blue jacket
  [0.16, 0.06, 0.07], // muted burgundy bag
];

const SHOES: readonly (readonly [number, number, number])[] = [
  [0.34, 0.33, 0.31], // off-white trainers
  [0.05, 0.045, 0.045], // black shoes
  [0.12, 0.07, 0.04], // brown leather
  [0.07, 0.09, 0.15], // navy trainers
  [0.16, 0.16, 0.15], // grey trainers
];

interface LaneMeasure {
  readonly lane: PavementLane;
  readonly cumLen: readonly number[];
  readonly totalLength: number;
  readonly midX: number;
  readonly midY: number;
  readonly radius: number;
}

interface InternalPerson extends Person {
  laneIndex: number;
  laneS: number;
  laneDir: 1 | -1;
  homeX: number;
  homeY: number;
  homeHeading: number;
  spotKey: string | null;
  dodgeHold: number;
}

/**
 * Pedestrians walking along pavements and standing at shop windows, bus stops and in pairs.
 * Knows nothing of rendering; guarantees nobody ever steps into the road or gets passed through by a car.
 */
export class Crowd {
  private readonly items: InternalPerson[] = [];
  private readonly lanes: readonly LaneMeasure[];
  private readonly treeBuckets = new Map<number, TreeTrunk[]>();
  private readonly takenSpots = new Set<string>();
  private readonly obstaclePool: ImmovablePerson[] = [];
  private nextId = 1;
  private spawnTimer = 0;

  constructor(
    readonly data: PeopleData,
    private readonly ground: Ground,
    private readonly options: PeopleOptions,
    focus: { readonly x: number; readonly y: number },
  ) {
    if (!data.characters.length) throw new Error('people.json has no characters');
    this.lanes = data.places.lanes.map(measureLane);
    for (const tree of data.places.trees) {
      const key = bucketKey(Math.floor(tree[0] / TREE_BUCKET), Math.floor(tree[1] / TREE_BUCKET));
      const list = this.treeBuckets.get(key);
      if (list) list.push(tree);
      else this.treeBuckets.set(key, [tree]);
    }
    this.populate(focus.x, focus.y, (x, y) => Math.hypot(x - focus.x, y - focus.y) >= 5);
  }

  get people(): readonly Person[] {
    return this.items;
  }

  /** Advance all pedestrians by `dt` seconds, steering round obstacles, each other, and nearby vehicles. */
  update(dt: number, player: Player, viewer: Viewer, traffic: readonly Box[] = []): void {
    if (!(dt >= 0)) throw new Error(`Invalid dt: ${dt}`);
    for (const p of this.items) {
      p.prevX = p.x;
      p.prevY = p.y;
      p.prevZ = p.z;
      p.prevHeading = p.heading;
    }
    if (dt === 0) return;

    this.spawnTimer -= dt;
    if (this.spawnTimer <= 0) {
      this.spawnTimer = 0.45;
      this.pruneAndPopulate(viewer, player);
    }

    const cars: readonly Box[] = [player, ...traffic];
    const substeps = dt > 0.04 ? 2 : 1;
    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) {
      this.stepAll(h, player, cars);
    }
  }

  /**
   * Immovable wall-like obstacles for pedestrians close to the car, so if a pedestrian is cornered
   * against a wall and cannot get clear, the car stops against them as it does against a wall.
   */
  obstaclesNear(x: number, y: number, radius = 12): readonly MovingObstacle[] {
    const out: MovingObstacle[] = [];
    const r2 = radius * radius;
    let poolIndex = 0;
    for (const p of this.items) {
      const dx = p.x - x;
      const dy = p.y - y;
      if (dx * dx + dy * dy > r2) continue;
      let obs = this.obstaclePool[poolIndex];
      if (!obs) {
        obs = new ImmovablePerson();
        this.obstaclePool.push(obs);
      }
      obs.x = p.x;
      obs.y = p.y;
      obs.heading = p.heading;
      out.push(obs);
      poolIndex++;
    }
    return out;
  }

  /** Whether a point is safely up on the pavement with kerb margin. */
  isSafePavement(x: number, y: number): boolean {
    if (!this.ground.paved(x, y)) return false;
    return (
      this.ground.paved(x + KERB_PROBE, y)
      && this.ground.paved(x - KERB_PROBE, y)
      && this.ground.paved(x, y + KERB_PROBE)
      && this.ground.paved(x, y - KERB_PROBE)
    );
  }

  private stepAll(dt: number, player: Player, cars: readonly Box[]): void {
    const playerSpeed = Math.hypot(player.vx, player.vy);

    for (let i = 0; i < this.items.length; i++) {
      const p = this.items[i]!;
      const startX = p.x;
      const startY = p.y;

      // 1. Check whether any car (especially the player's car or its near-term path) is dangerously close.
      const threat = this.carThreat(p.x, p.y, player, playerSpeed, cars);
      let vx = 0;
      let vy = 0;
      let desiredHeading = p.heading;

      if (threat) {
        p.dodging = true;
        p.dodgeHold = 0.65;
        // Pick the best safe paved escape direction away from the car and clear of walls.
        const escape = this.chooseEscape(p.x, p.y, threat.nx, threat.ny, threat.car);
        const urgency = threat.gap < 0.8 ? 1.0 : Math.min(1, (CAR_ALERT_GAP - threat.gap) / (CAR_ALERT_GAP - 0.5));
        const speed = DODGE_SPEED * (0.65 + 0.35 * urgency);
        vx = escape.dx * speed;
        vy = escape.dy * speed;
        desiredHeading = Math.atan2(escape.dy, escape.dx);
      } else if (p.dodgeHold > 0) {
        p.dodgeHold = Math.max(0, p.dodgeHold - dt);
        p.dodging = p.dodgeHold > 0;
        desiredHeading = Math.atan2(player.y - p.y, player.x - p.x);
      } else {
        p.dodging = false;
        if (p.activity === 'walk') {
          const lane = this.lanes[p.laneIndex]!;
          p.laneS += p.laneDir * p.walkSpeed * dt;
          if (p.laneS >= lane.totalLength - 0.6) {
            p.laneS = lane.totalLength - 0.6;
            p.laneDir = -1;
          } else if (p.laneS <= 0.6) {
            p.laneS = 0.6;
            p.laneDir = 1;
          }
          // Aim slightly ahead along the lane so turns around corners feel smooth.
          const targetS = Math.max(0, Math.min(lane.totalLength, p.laneS + p.laneDir * 1.4));
          const target = sampleLane(lane, targetS);
          const toX = target.x - p.x;
          const toY = target.y - p.y;
          const toLen = Math.hypot(toX, toY);
          if (toLen > 0.05) {
            vx = (toX / toLen) * p.walkSpeed;
            vy = (toY / toLen) * p.walkSpeed;
          }
          // Keep laneS roughly synced if dodging or avoiding pushed the walker laterally.
          if (toLen > 3.5) {
            p.laneS = nearestLaneS(lane, p.x, p.y);
          }
        } else {
          // Standing person: gently return to their shop/bus/chat spot if previously displaced by a car.
          const dx = p.homeX - p.x;
          const dy = p.homeY - p.y;
          const dist = Math.hypot(dx, dy);
          if (dist > 0.25) {
            const s = Math.min(1.0, dist * 1.4);
            vx = (dx / dist) * s;
            vy = (dy / dist) * s;
            desiredHeading = Math.atan2(dy, dx);
          } else {
            desiredHeading = p.homeHeading;
          }
        }
      }

      // 2. Social-force avoidance of other pedestrians (gentle lateral sidestep + separation).
      for (let j = 0; j < this.items.length; j++) {
        if (i === j) continue;
        const other = this.items[j]!;
        const dx = p.x - other.x;
        const dy = p.y - other.y;
        const dist = Math.hypot(dx, dy);
        if (dist >= PERSON_AVOID_RANGE || dist < 1e-4) continue;
        const nx = dx / dist;
        const ny = dy / dist;
        const strength = ((PERSON_AVOID_RANGE - dist) / PERSON_AVOID_RANGE) ** 2;
        if (p.activity === 'walk' && !p.dodging) {
          // Pass smoothly on the left (British pavement habit) when walking toward someone.
          const sideX = -ny;
          const sideY = nx;
          vx += (nx * 1.1 + sideX * 0.65) * strength * 1.5;
          vy += (ny * 1.1 + sideY * 0.65) * strength * 1.5;
        } else if (dist < PERSON_MIN_GAP + 0.15) {
          vx += nx * strength * 1.6;
          vy += ny * strength * 1.6;
        }
      }

      // 3. Smooth avoidance of walls, street furniture, and tree trunks.
      const obsForce = this.obstacleRepulsion(p.x, p.y);
      vx += obsForce.fx;
      vy += obsForce.fy;

      // Clamp maximum speed (natural walking vs brisk sidestep).
      const maxSpd = p.dodging ? DODGE_SPEED : Math.max(p.walkSpeed, 1.35);
      const spd = Math.hypot(vx, vy);
      if (spd > maxSpd) {
        vx = (vx / spd) * maxSpd;
        vy = (vy / spd) * maxSpd;
      }

      // 4. Apply movement with strict pavement-only containment!
      let nx = p.x + vx * dt;
      let ny = p.y + vy * dt;

      // Resolve hard overlaps against walls, trees, and cars first, then keep on pavement.
      const resolved = this.resolveHardConstraints(nx, ny, p.x, p.y, cars);
      nx = resolved.x;
      ny = resolved.y;

      // Strict pavement invariant: never step into the road!
      if (!this.isSafePavement(nx, ny)) {
        // Try sliding along X or Y individually, or pulling back toward the last safe point.
        if (this.isSafePavement(nx, p.y)) {
          ny = p.y;
        } else if (this.isSafePavement(p.x, ny)) {
          nx = p.x;
        } else if (this.ground.paved(nx, ny) && !this.isSafePavement(p.x, p.y)) {
          // Already near kerb margin (e.g. pushed by car); accept any point still paved and closer to safety.
        } else {
          // Search a small fan of nearby safe paved points so we slide smoothly along curved kerbs.
          const stepLen = Math.hypot(nx - p.x, ny - p.y);
          let bestX = p.x;
          let bestY = p.y;
          let bestDot = 0;
          if (stepLen > 1e-4) {
            const baseAng = Math.atan2(ny - p.y, nx - p.x);
            for (const delta of [0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4]) {
              const ang = baseAng + delta;
              const cx = p.x + Math.cos(ang) * stepLen;
              const cy = p.y + Math.sin(ang) * stepLen;
              if (this.isSafePavement(cx, cy) && !this.overlapsAnyCar(cx, cy, cars)) {
                const dot = Math.cos(delta);
                if (dot > bestDot) {
                  bestDot = dot;
                  bestX = cx;
                  bestY = cy;
                }
              }
            }
          }
          nx = bestX;
          ny = bestY;
        }
      }

      p.x = nx;
      p.y = ny;
      p.z = this.ground.height(p.x, p.y);

      // 5. Tie gait phase strictly to actual ground distance walked so feet never slide!
      const moved = Math.hypot(p.x - startX, p.y - startY);
      const actualSpeed = moved / dt;
      if (moved > 1e-5) {
        p.walkPhase = (p.walkPhase + moved / p.stride) % 1;
        if (p.activity === 'walk' && !p.dodging && actualSpeed > 0.25) {
          desiredHeading = Math.atan2(p.y - startY, p.x - startX);
        }
      }
      const targetWalkWeight = Math.min(1, actualSpeed / 0.45);
      p.walkWeight += (targetWalkWeight - p.walkWeight) * (1 - Math.exp(-dt * 11));
      p.idlePhase = (p.idlePhase + dt * 0.24) % 1;

      const turnErr = wrapAngle(desiredHeading - p.heading);
      p.heading = wrapAngle(p.heading + turnErr * (1 - Math.exp(-dt * 8)));
    }

    // 6. Final pairwise hard separation pass (keeping everyone strictly on pavement and clear of cars).
    for (let i = 0; i < this.items.length; i++) {
      const a = this.items[i]!;
      for (let j = i + 1; j < this.items.length; j++) {
        const b = this.items[j]!;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy);
        if (dist >= PERSON_MIN_GAP || dist < 1e-5) continue;
        const push = (PERSON_MIN_GAP - dist) * 0.5;
        const nx = (dx / dist) * push;
        const ny = (dy / dist) * push;
        if (this.isSafePavement(a.x - nx, a.y - ny) && !this.overlapsAnyCar(a.x - nx, a.y - ny, cars)) {
          a.x -= nx;
          a.y -= ny;
          a.z = this.ground.height(a.x, a.y);
        }
        if (this.isSafePavement(b.x + nx, b.y + ny) && !this.overlapsAnyCar(b.x + nx, b.y + ny, cars)) {
          b.x += nx;
          b.y += ny;
          b.z = this.ground.height(b.x, b.y);
        }
      }
    }
  }

  private carThreat(
    x: number,
    y: number,
    player: Player,
    playerSpeed: number,
    cars: readonly Box[],
  ): { readonly nx: number; readonly ny: number; readonly gap: number; readonly car: Box } | undefined {
    let worst: { nx: number; ny: number; gap: number; car: Box } | undefined;

    for (const car of cars) {
      const d = boxSignedDistance(car, x, y);
      if (d.gap >= CAR_ALERT_GAP + 2.5) continue;
      const isPlayer = car === player;
      // Ignore cars cruising safely down the middle of the road unless they are genuinely close or aimed at the pavement.
      let effectiveGap = d.gap;
      if (isPlayer && playerSpeed > 0.6) {
        // Check a short forecast box 0.45 s ahead along the player's actual velocity.
        const look = Math.min(3.5, playerSpeed * 0.45);
        const future: Box = {
          x: player.x + (player.vx / playerSpeed) * look,
          y: player.y + (player.vy / playerSpeed) * look,
          heading: player.heading,
          halfLength: player.halfLength + 0.2,
          halfWidth: player.halfWidth + 0.15,
        };
        const fd = boxSignedDistance(future, x, y);
        if (fd.gap < effectiveGap) {
          effectiveGap = fd.gap;
        }
      }
      const threshold = isPlayer ? CAR_ALERT_GAP : 1.1;
      if (effectiveGap < threshold && (!worst || effectiveGap < worst.gap)) {
        worst = { nx: d.nx, ny: d.ny, gap: effectiveGap, car };
      }
    }
    return worst;
  }

  /** Choose the escape direction that maximises distance from the car while staying on safe pavement and clear of walls. */
  private chooseEscape(x: number, y: number, awayX: number, awayY: number, car: Box): { readonly dx: number; readonly dy: number } {
    const baseAng = Math.atan2(awayY, awayX);
    let bestAng = baseAng;
    let bestScore = -Infinity;
    for (let k = 0; k < 16; k++) {
      const ang = baseAng + (k * Math.PI * 2) / 16;
      const dx = Math.cos(ang);
      const dy = Math.sin(ang);
      const tx = x + dx * 0.7;
      const ty = y + dy * 0.7;
      const paved = this.isSafePavement(tx, ty) ? 3.0 : this.ground.paved(tx, ty) ? 1.0 : -10.0;
      const wGap = this.minObstacleGap(tx, ty);
      const wallScore = wGap < WALL_CLEARANCE ? -6.0 : Math.min(wGap, 1.2);
      const carGap = boxSignedDistance(car, tx, ty).gap;
      const align = dx * awayX + dy * awayY;
      const score = paved + wallScore + carGap * 2.5 + align * 0.8;
      if (score > bestScore) {
        bestScore = score;
        bestAng = ang;
      }
    }
    return { dx: Math.cos(bestAng), dy: Math.sin(bestAng) };
  }

  private obstacleRepulsion(x: number, y: number): { readonly fx: number; readonly fy: number } {
    let fx = 0;
    let fy = 0;
    for (const [x1, y1, x2, y2] of this.ground.wallsNear(x, y)) {
      const [dx, dy, dist] = segmentDelta(x, y, x1, y1, x2, y2);
      if (dist >= WALL_REPEL || dist < 1e-5) continue;
      const s = ((WALL_REPEL - dist) / WALL_REPEL) * 2.4;
      fx += (dx / dist) * s;
      fy += (dy / dist) * s;
    }
    for (const [tx, ty, tr] of this.treesNear(x, y)) {
      const dx = x - tx;
      const dy = y - ty;
      const dist = Math.hypot(dx, dy);
      const limit = tr + WALL_REPEL;
      if (dist >= limit || dist < 1e-5) continue;
      const s = ((limit - dist) / WALL_REPEL) * 2.4;
      fx += (dx / dist) * s;
      fy += (dy / dist) * s;
    }
    return { fx, fy };
  }

  private minObstacleGap(x: number, y: number): number {
    let gap = 99;
    for (const [x1, y1, x2, y2] of this.ground.wallsNear(x, y)) {
      const [, , dist] = segmentDelta(x, y, x1, y1, x2, y2);
      if (dist < gap) gap = dist;
    }
    for (const [tx, ty, tr] of this.treesNear(x, y)) {
      const dist = Math.hypot(x - tx, y - ty) - tr;
      if (dist < gap) gap = dist;
    }
    return gap;
  }

  private resolveHardConstraints(
    x: number,
    y: number,
    prevX: number,
    prevY: number,
    cars: readonly Box[],
  ): { readonly x: number; readonly y: number } {
    let cx = x;
    let cy = y;
    for (const [x1, y1, x2, y2] of this.ground.wallsNear(cx, cy)) {
      const [dx, dy, dist] = segmentDelta(cx, cy, x1, y1, x2, y2);
      if (dist < WALL_CLEARANCE && dist > 1e-5) {
        const push = WALL_CLEARANCE - dist;
        cx += (dx / dist) * push;
        cy += (dy / dist) * push;
      }
    }
    for (const [tx, ty, tr] of this.treesNear(cx, cy)) {
      const dx = cx - tx;
      const dy = cy - ty;
      const dist = Math.hypot(dx, dy);
      const limit = tr + TREE_MARGIN;
      if (dist < limit && dist > 1e-5) {
        const push = limit - dist;
        cx += (dx / dist) * push;
        cy += (dy / dist) * push;
      }
    }
    // Never let a pedestrian walk into a car's footprint.
    for (const car of cars) {
      const d = boxSignedDistance(car, cx, cy);
      const minGap = PERSON_RADIUS + 0.08;
      if (d.gap < minGap) {
        const push = minGap - d.gap;
        const px = cx + d.nx * push;
        const py = cy + d.ny * push;
        // Only push onto pavement; if pushing off-pavement into the road, keep at prev safe position
        // (the vehicle's own wall-like collision with ImmovablePerson will stop the car!).
        if (this.ground.paved(px, py)) {
          cx = px;
          cy = py;
        } else {
          return { x: prevX, y: prevY };
        }
      }
    }
    return { x: cx, y: cy };
  }

  private overlapsAnyCar(x: number, y: number, cars: readonly Box[]): boolean {
    for (const car of cars) {
      if (boxSignedDistance(car, x, y).gap < PERSON_RADIUS + 0.05) return true;
    }
    return false;
  }

  private treesNear(x: number, y: number): TreeTrunk[] {
    const ci = Math.floor(x / TREE_BUCKET);
    const cj = Math.floor(y / TREE_BUCKET);
    const out: TreeTrunk[] = [];
    for (let i = ci - 1; i <= ci + 1; i++) {
      for (let j = cj - 1; j <= cj + 1; j++) {
        const list = this.treeBuckets.get(bucketKey(i, j));
        if (list) for (const t of list) out.push(t);
      }
    }
    return out;
  }

  private pruneAndPopulate(viewer: Viewer, player: Player): void {
    const removeR = this.options.range + 18;
    for (let i = this.items.length - 1; i >= 0; i--) {
      const p = this.items[i]!;
      if (Math.hypot(p.x - viewer.x, p.y - viewer.y) > removeR) {
        if (p.spotKey) this.takenSpots.delete(p.spotKey);
        this.items.splice(i, 1);
      }
    }
    this.populate(viewer.x, viewer.y, (x, y) => unseen(viewer, x, y), player);
  }

  /**
   * Populate pedestrians around (fx, fy) proportional to local street density (busy in the High Street,
   * sparse on rural stretches). People only appear
   * where `allowed`.
   */
  private populate(fx: number, fy: number, allowed: (x: number, y: number) => boolean, player?: Player): void {
    const range = this.options.range;

    // Collect lanes within range and measure total density-weighted length to scale target crowd size.
    const nearLanes: { index: number; m: LaneMeasure; weight: number }[] = [];
    let totalWeightedLen = 0;
    let maxDensity = 0;
    for (let i = 0; i < this.lanes.length; i++) {
      const m = this.lanes[i]!;
      if (Math.hypot(m.midX - fx, m.midY - fy) > range + m.radius) continue;
      const w = m.totalLength * m.lane.density;
      nearLanes.push({ index: i, m, weight: w });
      totalWeightedLen += w;
      if (m.lane.density > maxDensity) maxDensity = m.lane.density;
    }
    if (!nearLanes.length) return;

    // Busy on the High Street (density ~4.5 -> full count), sparse elsewhere (density ~0.45 -> ~20% count).
    const busyness = Math.min(1, Math.max(0.18, maxDensity / 4.0));
    const targetCount = Math.max(2, Math.round(this.options.count * busyness));
    if (this.items.length >= targetCount) return;

    // Standers (shop windows, bus stops, talking pairs): ~30% of the local crowd.
    const desiredStanders = Math.round(targetCount * 0.30);
    let currentStanders = this.items.filter((p) => p.activity === 'stand').length;

    // 1. Place talking pairs first in busy town stretches.
    if (currentStanders + 1 < desiredStanders) {
      const chats = this.data.places.chats
        .map((c, idx) => ({ c, key: `chat:${idx}`, d: Math.hypot(c.a[0] - fx, c.a[1] - fy) }))
        .filter((e) => allowed(e.c.a[0], e.c.a[1]) && allowed(e.c.b[0], e.c.b[1]) && e.d <= range - 4 && !this.takenSpots.has(e.key));
      shuffle(chats, this.options.random);
      for (const { c, key } of chats) {
        if (currentStanders + 2 > desiredStanders || this.items.length + 2 > targetCount) break;
        if (this.options.random() > 0.45) continue;
        if (!this.canSpawnAt(c.a[0], c.a[1], player) || !this.canSpawnAt(c.b[0], c.b[1], player)) continue;
        this.takenSpots.add(key);
        this.items.push(this.makePerson('stand', c.a[0], c.a[1], c.a[2], -1, 0, 1, key));
        this.items.push(this.makePerson('stand', c.b[0], c.b[1], c.b[2], -1, 0, 1, key));
        currentStanders += 2;
      }
    }

    // 2. Place shop-window browsers and bus-stop waiters.
    if (currentStanders < desiredStanders) {
      const spots = this.data.places.spots
        .map((s, idx) => ({ s, key: `spot:${idx}`, d: Math.hypot(s.x - fx, s.y - fy) }))
        .filter((e) => allowed(e.s.x, e.s.y) && e.d <= range - 4 && !this.takenSpots.has(e.key));
      shuffle(spots, this.options.random);
      for (const { s, key } of spots) {
        if (currentStanders >= desiredStanders || this.items.length >= targetCount) break;
        if (!this.canSpawnAt(s.x, s.y, player)) continue;
        this.takenSpots.add(key);
        this.items.push(this.makePerson('stand', s.x, s.y, s.heading, -1, 0, 1, key));
        currentStanders++;
      }
    }

    // 3. Fill remaining slots with walkers moving in both directions along building-side pavement lanes.
    let attempts = 0;
    while (this.items.length < targetCount && attempts++ < targetCount * 8) {
      let pick = this.options.random() * totalWeightedLen;
      let chosen = nearLanes[nearLanes.length - 1]!;
      for (const entry of nearLanes) {
        pick -= entry.weight;
        if (pick <= 0) {
          chosen = entry;
          break;
        }
      }
      const s = 0.8 + this.options.random() * Math.max(0.1, chosen.m.totalLength - 1.6);
      const pt = sampleLane(chosen.m, s);
      const dist = Math.hypot(pt.x - fx, pt.y - fy);
      if (dist > range - 2 || !allowed(pt.x, pt.y)) continue;
      if (!this.canSpawnAt(pt.x, pt.y, player)) continue;
      const dir: 1 | -1 = this.options.random() < 0.5 ? 1 : -1;
      const ahead = sampleLane(chosen.m, Math.max(0, Math.min(chosen.m.totalLength, s + dir * 1.0)));
      const heading = Math.atan2(ahead.y - pt.y, ahead.x - pt.x);
      this.items.push(this.makePerson('walk', pt.x, pt.y, heading, chosen.index, s, dir, null));
    }
  }

  private canSpawnAt(x: number, y: number, player?: Player): boolean {
    if (!this.isSafePavement(x, y)) return false;
    if (this.minObstacleGap(x, y) < WALL_CLEARANCE) return false;
    if (player && boxSignedDistance(player, x, y).gap < 2.5) return false;
    for (const p of this.items) {
      if (Math.hypot(p.x - x, p.y - y) < 1.1) return false;
    }
    return true;
  }

  private makePerson(
    activity: 'walk' | 'stand',
    x: number,
    y: number,
    heading: number,
    laneIndex: number,
    laneS: number,
    laneDir: 1 | -1,
    spotKey: string | null,
  ): InternalPerson {
    const rng = this.options.random;
    const character = Math.floor(rng() * this.data.characters.length);
    const info = this.data.characters[character]!;
    const z = this.ground.height(x, y);
    const outfit = randomOutfit(rng, info.dress);
    const walkSpeed = 1.1 + rng() * 0.5; // 1.1 to 1.6 m/s
    return {
      id: this.nextId++,
      character,
      stride: info.stride,
      outfit,
      walkSpeed,
      activity,
      x,
      y,
      z,
      heading,
      prevX: x,
      prevY: y,
      prevZ: z,
      prevHeading: heading,
      walkPhase: rng(),
      idlePhase: rng(),
      walkWeight: activity === 'walk' ? 1 : 0,
      dodging: false,
      laneIndex,
      laneS,
      laneDir,
      homeX: x,
      homeY: y,
      homeHeading: heading,
      spotKey,
      dodgeHold: 0,
    };
  }
}

/** Whether someone could appear here without the player noticing: behind them, or too far off to catch the eye. */
function unseen(viewer: Viewer, x: number, y: number): boolean {
  const [dx, dy] = [x - viewer.x, y - viewer.y];
  return Math.hypot(dx, dy) > 85 || dx * Math.cos(viewer.heading) + dy * Math.sin(viewer.heading) < 0;
}

/** Immovable circular obstacle matching Vehicle's wall-stop physics when a pedestrian cannot get clear. */
class ImmovablePerson implements MovingObstacle {
  x = 0;
  y = 0;
  heading = 0;
  // Vehicle.contact rounds corners by 0.30 m, so halfLength = halfWidth = 0.30 m is an exact 0.30 m circle.
  readonly halfLength = PERSON_RADIUS;
  readonly halfWidth = PERSON_RADIUS;
  readonly vx = 0;
  readonly vy = 0;
  readonly spin = 0;
  readonly mass = Infinity;
  readonly inertia = Infinity;
  hit(): void {}
}

function randomOutfit(rng: () => number, dress: boolean): Outfit {
  const pick = <T>(list: readonly T[]): T => list[Math.floor(rng() * list.length)]!;
  const jitter = (rgb: readonly [number, number, number]): readonly [number, number, number] => {
    const s = 0.88 + rng() * 0.24;
    return [rgb[0] * s, rgb[1] * s, rgb[2] * s];
  };
  return {
    top: jitter(pick(dress ? DRESSES : TOPS)),
    bottom: jitter(pick(BOTTOMS)),
    outer: jitter(pick(OUTERS)),
    shoes: jitter(pick(SHOES)),
    skinShift: (rng() - 0.5) * 0.12,
  };
}

function measureLane(lane: PavementLane): LaneMeasure {
  const cumLen = [0];
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < lane.points.length; i++) {
    const [x, y] = lane.points[i]!;
    sumX += x;
    sumY += y;
    if (i > 0) {
      const [px, py] = lane.points[i - 1]!;
      cumLen.push(cumLen[i - 1]! + Math.hypot(x - px, y - py));
    }
  }
  const midX = sumX / lane.points.length;
  const midY = sumY / lane.points.length;
  let radius = 0;
  for (const [x, y] of lane.points) radius = Math.max(radius, Math.hypot(x - midX, y - midY));
  return { lane, cumLen, totalLength: cumLen[cumLen.length - 1]!, midX, midY, radius };
}

function sampleLane(m: LaneMeasure, s: number): { readonly x: number; readonly y: number } {
  const clamped = Math.max(0, Math.min(m.totalLength, s));
  const pts = m.lane.points;
  for (let i = 1; i < pts.length; i++) {
    if (clamped <= m.cumLen[i]! || i === pts.length - 1) {
      const a = m.cumLen[i - 1]!;
      const seg = Math.max(m.cumLen[i]! - a, 1e-6);
      const t = Math.max(0, Math.min(1, (clamped - a) / seg));
      const [ax, ay] = pts[i - 1]!;
      const [bx, by] = pts[i]!;
      return { x: ax + (bx - ax) * t, y: ay + (by - ay) * t };
    }
  }
  const [x, y] = pts[0]!;
  return { x, y };
}

function nearestLaneS(m: LaneMeasure, x: number, y: number): number {
  const pts = m.lane.points;
  let bestD = Infinity;
  let bestS = 0;
  for (let i = 1; i < pts.length; i++) {
    const [ax, ay] = pts[i - 1]!;
    const [bx, by] = pts[i]!;
    const wx = bx - ax;
    const wy = by - ay;
    const len2 = Math.max(wx * wx + wy * wy, 1e-9);
    const t = Math.max(0, Math.min(1, ((x - ax) * wx + (y - ay) * wy) / len2));
    const d = Math.hypot(x - (ax + t * wx), y - (ay + t * wy));
    if (d < bestD) {
      bestD = d;
      bestS = m.cumLen[i - 1]! + t * (m.cumLen[i]! - m.cumLen[i - 1]!);
    }
  }
  return bestS;
}

/** Signed distance and outward unit normal from an oriented Box to point (x, y). Negative gap means inside the box. */
export function boxSignedDistance(box: Box, x: number, y: number): { readonly gap: number; readonly nx: number; readonly ny: number } {
  const dx = x - box.x;
  const dy = y - box.y;
  const c = Math.cos(box.heading);
  const s = Math.sin(box.heading);
  const along = dx * c + dy * s;
  const across = dy * c - dx * s;
  const cx = Math.max(-box.halfLength, Math.min(box.halfLength, along));
  const cy = Math.max(-box.halfWidth, Math.min(box.halfWidth, across));
  const ex = along - cx;
  const ey = across - cy;
  const outside = Math.hypot(ex, ey);
  if (outside > 1e-6) {
    return { gap: outside, nx: (ex * c - ey * s) / outside, ny: (ex * s + ey * c) / outside };
  }
  const remX = box.halfLength - Math.abs(along);
  const remY = box.halfWidth - Math.abs(across);
  if (remY <= remX) {
    const sgn = across >= 0 ? 1 : -1;
    return { gap: -remY, nx: -sgn * s, ny: sgn * c };
  }
  const sgn = along >= 0 ? 1 : -1;
  return { gap: -remX, nx: sgn * c, ny: sgn * s };
}

function segmentDelta(x: number, y: number, x1: number, y1: number, x2: number, y2: number): readonly [number, number, number] {
  const wx = x2 - x1;
  const wy = y2 - y1;
  const t = Math.max(0, Math.min(1, ((x - x1) * wx + (y - y1) * wy) / Math.max(wx * wx + wy * wy, 1e-9)));
  const dx = x - (x1 + t * wx);
  const dy = y - (y1 + t * wy);
  return [dx, dy, Math.hypot(dx, dy)];
}

function wrapAngle(a: number): number {
  return Math.atan2(Math.sin(a), Math.cos(a));
}

function bucketKey(i: number, j: number): number {
  return (i + 32768) * 65536 + (j + 32768);
}

function shuffle<T>(array: T[], rng: () => number): void {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [array[i], array[j]] = [array[j]!, array[i]!];
  }
}
