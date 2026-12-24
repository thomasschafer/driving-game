import * as THREE from 'three/webgpu';

/**
 * Live reflections for the car: a small cube map of the street around it, redrawn one face per frame.
 */
export class Reflections {
  private readonly target: THREE.CubeRenderTarget;
  private readonly cameras: THREE.Camera[];
  private readonly rig: THREE.CubeCamera;
  private face = 0;

  constructor(private readonly renderer: THREE.WebGPURenderer, private readonly scene: THREE.Scene, size = 256) {
    this.target = new THREE.CubeRenderTarget(size, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.rig = new THREE.CubeCamera(0.5, 5000, this.target);
    this.cameras = this.rig.children as THREE.Camera[];
  }

  get texture(): THREE.Texture {
    return this.target.texture;
  }

  /** Draw all six faces now, for start-up and jumps. */
  refresh(position: THREE.Vector3, hidden: readonly THREE.Object3D[]): void {
    for (let i = 0; i < 6; i++) this.step(position, hidden);
  }

  step(position: THREE.Vector3, hidden: readonly THREE.Object3D[]): void {
    if (this.face === 0) this.rig.position.copy(position);
    if (this.rig.coordinateSystem !== this.renderer.coordinateSystem) {
      this.rig.coordinateSystem = this.renderer.coordinateSystem;
      this.rig.updateCoordinateSystem();
    }
    this.rig.updateMatrixWorld();
    const camera = this.cameras[this.face];
    if (!camera) throw new Error('Cube camera has too few faces');
    const visible = hidden.map((o) => o.visible);
    for (const o of hidden) o.visible = false;
    const previous = this.renderer.getRenderTarget();
    this.target.texture.generateMipmaps = this.face === 5;
    this.renderer.setRenderTarget(this.target, this.face);
    this.renderer.render(this.scene, camera);
    this.renderer.setRenderTarget(previous);
    hidden.forEach((o, i) => (o.visible = visible[i]!));
    this.face = (this.face + 1) % 6;
    if (this.face === 0) this.target.texture.needsPMREMUpdate = true;
  }
}
