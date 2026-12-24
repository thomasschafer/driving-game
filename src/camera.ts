import * as THREE from 'three/webgpu';
import type { Vehicle } from './car/vehicle';
import type { Ground } from './world/ground';

const DISTANCE = 6.9;
const HEIGHT = 2.05;

/** Follows behind the car, swinging out a little in turns and easing back under acceleration. */
export class ChaseCamera {
  readonly camera = new THREE.PerspectiveCamera(48, 1, 0.3, 6000);
  private yaw: number;
  private distance = DISTANCE;
  private height: number;

  constructor(private readonly vehicle: Vehicle, private readonly ground: Ground) {
    this.yaw = vehicle.heading;
    this.height = vehicle.z;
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
    this.distance += (DISTANCE + v.accel * 0.07 + v.speed * 0.02 - this.distance) * ease(2.5);
    this.height += (v.z - this.height) * ease(9);

    const reach = this.clear(v.x, v.y, this.yaw + Math.PI, this.distance);
    const x = v.x - Math.cos(this.yaw) * reach;
    const y = v.y - Math.sin(this.yaw) * reach;
    const z = Math.max(this.height + HEIGHT, this.ground.height(x, y) + 0.7);
    this.camera.position.set(x, z, -y);
    this.camera.lookAt(v.x + Math.cos(this.yaw) * 3.5, this.height + 1.12, -(v.y + Math.sin(this.yaw) * 3.5));
    // Upright phones get a taller view, so that there's still some street either side of the car.
    const base = ((48 + Math.min(v.speed, 40) * 0.28) * Math.PI) / 360;
    const half = Math.atan(Math.tan(base) / Math.min(1, this.camera.aspect * 1.15));
    this.camera.fov = Math.min((half * 360) / Math.PI, 78);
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
