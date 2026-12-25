import * as THREE from 'three/webgpu';
import { DETAIL_LAYER } from './render/layers';
import type { Vehicle } from './car/vehicle';
import type { Ground } from './world/ground';

/** A longish lens from well back, as in car photography: a wide one up close would bend the car out of shape. */
const LANDSCAPE = { distance: 8.6, fov: 34 };
/** Upright screens show less to the sides, so they stand further back and see more sky and road. */
const PORTRAIT = { distance: 10.4, fov: 50 };
/** How high the camera is above the road, and how far ahead of the car it looks. */
export interface View {
  readonly height: number;
  readonly ahead: number;
}

/** Follows behind the car, swinging out a little in turns and easing back under acceleration. */
export class ChaseCamera {
  readonly camera = new THREE.PerspectiveCamera(LANDSCAPE.fov, 1, 0.3, 6000);
  private yaw: number;
  private distance = LANDSCAPE.distance;
  private height: number;

  constructor(private vehicle: Vehicle, private readonly ground: Ground, public view: View) {
    this.yaw = vehicle.heading;
    this.height = vehicle.z;
    this.camera.layers.enable(DETAIL_LAYER);
  }

  /** Move to another car, straight away. */
  follow(vehicle: Vehicle): void {
    this.vehicle = vehicle;
    this.snap();
  }

  /** Hold the camera at a point relative to the car, looking at another, for inspecting things. */
  pin(eye: readonly number[], target: readonly number[], fov: number): void {
    const v = this.vehicle;
    const place = ([ahead = 0, side = 0, up = 0]: readonly number[]) => new THREE.Vector3(
      v.x + ahead * Math.cos(v.heading) - side * Math.sin(v.heading),
      v.z + up,
      -(v.y + ahead * Math.sin(v.heading) + side * Math.cos(v.heading)),
    );
    this.camera.position.copy(place(eye));
    this.camera.lookAt(place(target));
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
  }

  snap(): void {
    this.yaw = this.vehicle.heading;
    this.height = this.vehicle.z;
    this.update(0);
  }

  update(dt: number): void {
    const v = this.vehicle;
    const ease = (rate: number) => 1 - Math.exp(-rate * dt);
    const drift = v.speed > 2 ? Math.atan2(v.lateral, Math.abs(v.forward)) * 0.5 : 0;
    const delta = Math.atan2(Math.sin(v.heading + drift - this.yaw), Math.cos(v.heading + drift - this.yaw));
    this.yaw += delta * ease(2.2 + v.speed * 0.16);
    const upright = Math.min(1, Math.max(0, (1.25 - this.camera.aspect) / 0.6));
    const { distance, fov } = { distance: mix(LANDSCAPE.distance, PORTRAIT.distance, upright), fov: mix(LANDSCAPE.fov, PORTRAIT.fov, upright) };
    const wanted = distance + v.accel * 0.09 + v.speed * 0.025;
    this.distance = dt === 0 ? wanted : this.distance + (wanted - this.distance) * ease(2.5);
    this.height += (v.z - this.height) * ease(9);

    const reach = this.clear(v.x, v.y, this.yaw + Math.PI, this.distance);
    const x = v.x - Math.cos(this.yaw) * reach;
    const y = v.y - Math.sin(this.yaw) * reach;
    const z = Math.max(this.height + this.view.height, this.ground.heightOr(x, y, this.height) + 0.7);
    this.camera.position.set(x, z, -y);
    this.camera.lookAt(v.x + Math.cos(this.yaw) * this.view.ahead, this.height + 1.0, -(v.y + Math.sin(this.yaw) * this.view.ahead));
    this.camera.fov = fov + Math.min(v.speed, 40) * 0.2;
    this.camera.updateProjectionMatrix();
  }

  /** How far the camera can sit from the car before a wall gets in the way. */
  private clear(x: number, y: number, angle: number, distance: number): number {
    const dx = Math.cos(angle) * (distance + 0.4);
    const dy = Math.sin(angle) * (distance + 0.4);
    let nearest = 1;
    for (const [x1, y1, x2, y2] of this.ground.wallsNear(x, y)) {
      const wx = x2 - x1;
      const wy = y2 - y1;
      const cross = dx * wy - dy * wx;
      if (Math.abs(cross) < 1e-9) continue;
      const t = ((x1 - x) * wy - (y1 - y) * wx) / cross;
      const s = ((x1 - x) * dy - (y1 - y) * dx) / cross;
      if (t > 0.25 && t < nearest && s >= 0 && s <= 1) nearest = t;
    }
    return nearest * (distance + 0.4) - 0.4;
  }
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}
