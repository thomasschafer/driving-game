import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { attribute, uv, vec2 } from 'three/tsl';
import type { Quality } from '../quality';
import { DETAIL_LAYER } from '../render/layers';
import { type CarLook, type CarModels, type CarSize, type Lights, PLATES, wheelPlace } from '../world/cars';
import type { Ground } from '../world/ground';
import { DETAILED_TO } from '../world/parked';
import { type CarShape, type TrafficCar } from './car';
import type { Traffic } from './simulation';

/** Kilograms for each cubic metre of a car's outline, which comes to about 1.2 t for a small car and 2.1 t for a van. */
const DENSITY = 110;

const VANS = new Set(['panel', 'courier']);
/** Weyline Surrey green for the moving town buses. */
const BUS_COLOUR: readonly [number, number, number] = [0.009, 0.072, 0.042];
const BUS_MASS = 7400;

/** The traffic's types of vehicle: ordinary cars and vans matching parked ones, plus a single-decker town bus. */
export function trafficShapes(models: CarModels, parked: readonly CarLook[]): CarShape[] {
  if (!parked.length) throw new Error('There are no parked cars for the traffic to resemble');
  const vehicles: CarShape[] = parked.map(({ type }) => {
    const { length, width, height, rear, base } = models.size(type);
    return {
      name: type,
      kind: VANS.has(type) ? 'van' : 'car',
      front: length / 2 - rear,
      back: length / 2 + rear,
      half: width / 2,
      wheelbase: base,
      mass: length * width * height * DENSITY,
    };
  });
  const bus = models.size('bus');
  vehicles.push({
    name: 'bus',
    kind: 'bus',
    front: bus.length / 2 - bus.rear,
    back: bus.length / 2 + bus.rear,
    half: bus.width / 2,
    wheelbase: bus.base,
    mass: BUS_MASS,
  });
  return vehicles;
}

/** Types old enough to have no daytime running lights. */
const UNLIT = new Set(['runabout', 'panel', 'courier']);

/** The body's springs: how fast it rocks (rad/s), how much of that is damped, and how far it leans for each m/s². */
const SPRING = { rate: 9.5, damping: 0.6, pitch: 0.0062, roll: 0.0085 };
const BLINK = 0.72;
/** Instances each carry four wheels. */
const WHEELS = 4;

/** What a car looks like and how its body is moving. */
class Appearance {
  readonly lights: Lights = { brake: 0, left: 0, right: 0, running: 0 };
  /** Like one of the parked cars, though washed a little more often as it's in use. */
  readonly look: CarLook;
  /** On the ground under the car, facing the way it does. */
  readonly root = new THREE.Matrix4();
  readonly tilt = { pitch: 0, roll: 0, z: 0 };
  /** The last height that was known, for cars going where the ground isn't loaded. */
  private level = 0;
  detailed = false;
  distant = false;
  spin = 0;
  steer = 0;
  private readonly sway = { pitch: 0, pitchRate: 0, roll: 0, rollRate: 0 };
  private blink = 0;
  private settled = false;

  constructor(like: CarLook, plate: number, readonly size: CarSize, readonly body: THREE.Group) {
    this.look = { type: like.type, wheel: like.wheel, colour: like.colour, metallic: like.metallic, dirt: like.dirt * 0.8, plate, lights: this.lights };
    for (const mesh of body.children) mesh.userData.car = this.look;
  }

  /** Follows the car over the ground. */
  update(car: TrafficCar, ground: Ground, dt: number): void {
    const { size, tilt, sway, lights } = this;
    const [c, s] = [Math.cos(car.heading), Math.sin(car.heading)];
    const known = car.onRoute ? car.path.height(car.s) : undefined;
    const height = (along: number, across: number) => ground.heightOr(car.x + along * c - across * s, car.y + along * s + across * c, this.level);
    const [rear, front, half] = [size.rear, size.rear + size.base, size.hub];
    const [rl, rr, fl, fr] = known === undefined ? [height(rear, half), height(rear, -half), height(front, half), height(front, -half)] : [known, known, known, known];
    const pitch = Math.atan2((fl + fr - rl - rr) / 2, size.base);
    const roll = Math.atan2((fl + rl - fr - rr) / 2, 2 * half);
    // The origin is under the middle of the car, which is a little ahead of or behind the middle of its wheels.
    const z = (rl + rr) / 2 + ((fl + fr - rl - rr) / 2) * (-rear / size.base);
    const ease = this.settled ? 1 - Math.exp(-dt * 18) : 1;
    this.settled = true;
    tilt.pitch += (pitch - tilt.pitch) * ease;
    tilt.roll += (roll - tilt.roll) * ease;
    tilt.z += (z - tilt.z) * ease;
    this.level = z;

    const steps = Math.max(1, Math.ceil(dt * 60));
    for (let i = 0; i < steps; i++) {
      const h = dt / steps;
      const spring = (at: number, rate: number, wanted: number) => (SPRING.rate ** 2 * (wanted - at) - 2 * SPRING.damping * SPRING.rate * rate) * h;
      sway.pitchRate += spring(sway.pitch, sway.pitchRate, Math.max(-0.035, Math.min(0.02, car.a * SPRING.pitch)));
      sway.rollRate += spring(sway.roll, sway.rollRate, car.v * Math.abs(car.v) * car.axle.bend * SPRING.roll);
      sway.pitch += sway.pitchRate * h;
      sway.roll += sway.rollRate * h;
    }

    this.spin += (car.v * dt) / size.radius;
    const steer = Math.atan(size.base * car.axle.bend);
    this.steer += (steer - this.steer) * (1 - Math.exp(-dt * 14));

    this.blink = car.signal === 'none' ? 0 : this.blink + dt;
    const on = car.signal !== 'none' && this.blink % BLINK < BLINK / 2;
    const fade = (now: number, lit: boolean) => now + ((lit ? 1 : 0) - now) * (1 - Math.exp(-dt * 28));
    lights.brake = fade(lights.brake, car.braking);
    lights.left = fade(lights.left, on && car.signal !== 'right');
    lights.right = fade(lights.right, on && car.signal !== 'left');
    lights.running = UNLIT.has(this.look.type) ? 0 : 1;

    euler.set(tilt.roll, car.heading, tilt.pitch, 'YXZ');
    this.root.compose(place.set(car.x, tilt.z, -car.y), turn.setFromEuler(euler), ONE);
    // The body rocks about a point near the height of the hubs.
    euler.set(sway.roll, 0, sway.pitch);
    this.body.matrix.makeTranslation(0, size.radius, 0).multiply(rocking.makeRotationFromEuler(euler)).multiply(lowered.makeTranslation(0, -size.radius, 0)).premultiply(this.root);
    this.body.matrixWorldNeedsUpdate = true;
  }
}

const euler = new THREE.Euler();
const place = new THREE.Vector3();
const turn = new THREE.Quaternion();
const rocking = new THREE.Matrix4();
const lowered = new THREE.Matrix4();
const matrix = new THREE.Matrix4();
const ONE = new THREE.Vector3(1, 1, 1);

/** A head and shoulders, with the origin at the top of the seat. */
function driver(): THREE.BufferGeometry {
  const paint = (geometry: THREE.BufferGeometry, colour: readonly [number, number, number]) => {
    const { count } = geometry.getAttribute('position');
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(Array.from({ length: count }, () => colour).flat()), 3));
    return geometry;
  };
  const lathe = (points: readonly (readonly [number, number])[], around: number) => new THREE.LatheGeometry(points.map(([r, y]) => new THREE.Vector2(r, y)), around);
  const clothes = [0.016, 0.018, 0.024] as const;
  // Seen from above, shoulders are about twice as wide as they are deep.
  const torso = lathe([[0.17, -0.62], [0.185, -0.40], [0.20, -0.20], [0.205, -0.10], [0.17, -0.045], [0.09, -0.01], [0.05, 0.01]], 14).scale(0.62, 1, 1.12).rotateZ(0.2);
  const neck = lathe([[0.056, -0.03], [0.054, 0.08]], 8);
  const head = new THREE.SphereGeometry(0.1, 12, 9).scale(0.98, 1.24, 0.78).translate(0.012, 0.165, 0);
  const hair = new THREE.SphereGeometry(0.108, 12, 7, 0, Math.PI * 2, 0, Math.PI * 0.52).scale(0.98, 1.22, 0.80).rotateZ(0.35).translate(0.002, 0.172, 0);
  const arm = (side: number) => new THREE.CapsuleGeometry(0.045, 0.36, 2, 7).rotateZ(-1.05).rotateY(side * 0.22).translate(0.19, -0.23, side * 0.20);
  // As dark as the roof makes it in there.
  const skin = [0.062, 0.036, 0.026] as const;
  const whole = mergeGeometries([paint(torso, clothes), paint(neck, skin), paint(head, skin), paint(hair, [0.012, 0.009, 0.007]), paint(arm(1), clothes), paint(arm(-1), clothes)]);
  if (!whole) throw new Error('Could not put the driver together');
  return whole;
}

/** Darkness on the road under a car that the live shadows, which are of sunlight only, don't show. For a car 1 m by 1 m. */
function underside(count: number): THREE.InstancedMesh {
  const typical = { length: 4.4, width: 1.83, reach: 0.8 };
  const [length, width] = [typical.length + typical.reach * 2, typical.width + typical.reach * 2];
  const material = new THREE.MeshBasicNodeMaterial({ color: 0x000000, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 });
  const at = uv().sub(0.5).abs().mul(vec2(length, width));
  const outside = at.sub(vec2(typical.length / 2 - 0.3, typical.width / 2 - 0.27)).max(0).length();
  material.opacityNode = outside.div(typical.reach + 0.28).oneMinus().max(0).pow(2.2).mul(0.86);
  const mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(length / typical.length, width / typical.width).rotateX(-Math.PI / 2), material, count);
  mesh.frustumCulled = false;
  mesh.layers.set(DETAIL_LAYER);
  return mesh;
}

/** Metres within which the shade under cars shows. */
const SHADED_TO = 95;
/** Parked cars use number plates below this index; moving traffic takes the rest. */
const TRAFFIC_PLATES_FROM = 120;

/** Draws the traffic. */
export class Fleet {
  readonly root = new THREE.Group();
  private readonly shown = new Map<TrafficCar, Appearance>();
  private readonly shade: THREE.InstancedMesh;
  private readonly drivers: THREE.InstancedMesh;
  private readonly wheels = new Map<string, THREE.InstancedMesh>();
  /** Drawn as instances that every car shares, and listed afresh each frame, so that only those in use cost anything. */
  private readonly shared: readonly THREE.InstancedMesh[];
  private readonly most: number;
  private readonly plates: number[];
  /** Bodies of cars that have gone, by type, to use again. */
  private readonly spare = new Map<string, THREE.Group[]>();

  constructor(private readonly models: CarModels, private readonly ground: Ground, private readonly quality: Quality, private readonly parked: readonly CarLook[], private readonly random: () => number) {
    // One spare while a car that has gone gives up its place.
    const most = quality.traffic + 1;
    this.most = most;
    this.plates = Array.from({ length: PLATES - TRAFFIC_PLATES_FROM }, (_, i) => i + TRAFFIC_PLATES_FROM);
    if (this.plates.length < most) throw new Error('There are too few number plates left for the traffic');
    this.shade = underside(most);
    const clothes = new THREE.MeshStandardNodeMaterial({ metalness: 0, roughness: 0.85 });
    clothes.colorNode = attribute<'vec3'>('color', 'vec3');
    this.drivers = new THREE.InstancedMesh(driver(), clothes, most);
    this.drivers.layers.set(DETAIL_LAYER);
    this.drivers.frustumCulled = false;
    const designs = new Set([...parked.map((p) => p.wheel), 'bus']);
    for (const design of designs) this.wheels.set(design, models.wheels(design, most * WHEELS));
    this.shared = [this.shade, this.drivers, ...this.wheels.values()];
    for (const mesh of this.shared) {
      mesh.count = 0;
      this.root.add(mesh);
    }
  }

  update(traffic: Traffic, camera: THREE.Vector3, dt: number): void {
    for (const mesh of this.shared) mesh.count = 0;
    for (const [car, appearance] of this.shown) if (!traffic.cars.includes(car)) this.drop(car, appearance);
    for (const car of traffic.cars) {
      const known = this.shown.get(car);
      const appearance = known ?? this.dress(car);
      const seen = traffic.inSight(car);
      const distance = Math.hypot(car.x - camera.x, -car.y - camera.z);
      appearance.update(car, this.ground, dt);
      // Hold on to the detailed version a little longer than it takes to earn it, so as not to flicker between the two.
      const range = DETAILED_TO * this.quality.detailRange;
      const detailed = distance < (appearance.detailed ? range * 1.08 : range);
      appearance.body.visible = appearance.detailed = detailed;
      const distant = !detailed && seen;
      if (distant) this.models.crowds.show(appearance.look, appearance.body.matrix);
      else if (appearance.distant) this.models.crowds.hide(appearance.look);
      appearance.distant = distant;
      this.trim(appearance, distance);
    }
    for (const mesh of this.shared) mesh.instanceMatrix.needsUpdate = true;
  }

  /** Wheels, driver and shade, which are instances shared by every car. */
  private trim({ look, size, root, body, spin, steer, detailed }: Appearance, distance: number): void {
    if (distance < SHADED_TO) this.shade.setMatrixAt(this.shade.count++, matrix.makeScale(size.length, 1, size.width).setPosition(0, 0.02, 0).premultiply(root));
    if (!detailed) return;
    const wheels = this.wheels.get(look.wheel)!;
    for (let i = 0; i < WHEELS; i++) wheels.setMatrixAt(wheels.count++, wheelPlace(size, i, steer, spin, matrix).premultiply(root));
    this.drivers.setMatrixAt(this.drivers.count++, matrix.makeTranslation(size.seat[0] - 0.15, size.seat[1] + 0.05, size.seat[2] ?? 0.37).premultiply(body.matrix));
  }

  private dress(car: TrafficCar): Appearance {
    const plate = this.plates.shift()!;
    if (this.shown.size >= this.most) throw new Error('More traffic than there is room to draw');
    const like: CarLook = car.isBus
      ? { type: 'bus', wheel: 'bus', colour: BUS_COLOUR, metallic: false, dirt: 0.18 + this.random() * 0.2, plate }
      : (() => {
          const alike = this.parked.filter((p) => p.type === car.shape.name);
          const picked = alike[Math.floor(this.random() * alike.length)];
          if (!picked) throw new Error(`No parked car to copy for a "${car.shape.name}"`);
          return picked;
        })();
    const body = this.spare.get(like.type)?.pop() ?? this.models.car(like, false);
    body.matrixAutoUpdate = body.visible = false;
    const appearance = new Appearance(like, plate, this.models.size(like.type), body);
    this.shown.set(car, appearance);
    this.root.add(appearance.body);
    return appearance;
  }

  private drop(car: TrafficCar, appearance: Appearance): void {
    this.shown.delete(car);
    this.root.remove(appearance.body);
    const { type } = appearance.look;
    this.spare.set(type, [...(this.spare.get(type) ?? []), appearance.body]);
    this.models.crowds.hide(appearance.look);
    this.plates.push(appearance.look.plate);
  }
}
