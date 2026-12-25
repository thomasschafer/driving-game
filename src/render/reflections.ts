import * as THREE from 'three/webgpu';
import { clearcoatRoughness, cubeTexture, float, Fn, int, Loop, mrt, output, pmremTexture, positionView, positionWorld, uniform, uniformArray, vec4 } from 'three/tsl';

type Vec3 = THREE.Node<'vec3'>;
type Float = THREE.Node<'float'>;

/** What a physical material tells the node that it takes its reflections from. */
interface Asked {
  readonly getUV?: (node: THREE.Node, builder: THREE.NodeBuilder) => Vec3;
  readonly getTextureLevel?: (node: THREE.Node) => Float;
}

/** Surfaces smoother than this reflect the cube map itself, and rougher ones a blurred copy. */
const MIRROR = 0.2;
/** Rays towards the road are followed at most this far to begin with, in metres. */
const REACH = 60;

/** Keeps whatever is already in the picture's alpha, where reflections store distances, when something see-through is drawn over it. */
function keepsAlpha(material: THREE.Material): void {
  if (!material.transparent || material.blendDstAlpha !== null) return;
  if (material.blending === THREE.NormalBlending) {
    material.blending = THREE.CustomBlending;
    material.blendSrc = THREE.SrcAlphaFactor;
    material.blendDst = THREE.OneMinusSrcAlphaFactor;
  } else if (material.blending !== THREE.CustomBlending) return;
  material.blendSrcAlpha = THREE.ZeroFactor;
  material.blendDstAlpha = THREE.OneFactor;
  material.needsUpdate = true;
}

/** A surface's colour with its distance, or with its own opacity if it's see-through, as blending needs that. */
const withDistance = Fn((_: unknown, builder: THREE.NodeBuilder) => (builder.material?.transparent ? output : vec4(output.rgb, positionView.length())));

/**
 * Live reflections: a cube map of the street around the car, redrawn one face per frame. Its alpha holds how far away
 * everything is, so that `near` can show things where they'd really be reflected from each point of the car.
 */
export class Reflections {
  /** How high above the road the cube map is drawn from. */
  static readonly HEIGHT = 1.1;

  private readonly target: THREE.CubeRenderTarget;
  private readonly cameras: THREE.Camera[];
  private readonly rig: THREE.CubeCamera;
  /** Where each side of the cube was last drawn from: towards +x, -x, +y, -y, +z and -z. */
  private readonly origins = Array.from({ length: 6 }, () => new THREE.Vector3());
  private readonly ground = uniform(0);
  private readonly outputs = mrt({ output: withDistance() });
  private face = 0;

  constructor(private readonly renderer: THREE.WebGPURenderer, private readonly scene: THREE.Scene, private readonly size = 256) {
    this.target = new THREE.CubeRenderTarget(size, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.target.texture.name = 'output';
    this.rig = new THREE.CubeCamera(0.5, 5000, this.target);
    this.cameras = this.rig.children as THREE.Camera[];
  }

  /** For things that aren't the car itself, whose reflections come from far enough away not to need `near`. */
  get texture(): THREE.Texture {
    return this.target.texture;
  }

  /** The surroundings as an `envNode` for the car's materials. `steps` is how many times each ray's end is corrected. */
  near(steps: number): THREE.Node {
    return new Surroundings(this.target.texture as THREE.CubeTexture, this.size, uniformArray(this.origins, 'vec3'), this.ground, steps);
  }

  /** Draw all six faces now, for start-up and jumps. */
  refresh(position: THREE.Vector3, hidden: readonly THREE.Object3D[]): void {
    this.scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      for (const m of [o.material as THREE.Material | THREE.Material[]].flat()) keepsAlpha(m);
    });
    for (let i = 0; i < 6; i++) this.step(position, hidden);
  }

  step(position: THREE.Vector3, hidden: readonly THREE.Object3D[]): void {
    const { renderer, rig } = this;
    this.ground.value = position.y - Reflections.HEIGHT;
    rig.position.copy(position);
    if (rig.coordinateSystem !== renderer.coordinateSystem) {
      rig.coordinateSystem = renderer.coordinateSystem;
      rig.updateCoordinateSystem();
    }
    rig.updateMatrixWorld();
    const camera = this.cameras[this.face];
    if (!camera) throw new Error('Cube camera has too few faces');
    const { x, y, z } = camera.getWorldDirection(new THREE.Vector3());
    const side = x > 0.9 ? 0 : x < -0.9 ? 1 : y > 0.9 ? 2 : y < -0.9 ? 3 : z > 0.9 ? 4 : 5;
    this.origins[side]!.copy(position);

    const visible = hidden.map((o) => o.visible);
    for (const o of hidden) o.visible = false;
    const [target, outputs] = [renderer.getRenderTarget(), renderer.getMRT()];
    renderer.setRenderTarget(this.target, this.face);
    renderer.setMRT(this.outputs);
    renderer.render(this.scene, camera);
    renderer.setMRT(outputs);
    renderer.setRenderTarget(target);
    hidden.forEach((o, i) => (o.visible = visible[i]!));
    this.face = (this.face + 1) % 6;
    if (this.face === 0) this.target.texture.needsPMREMUpdate = true;
  }
}

/** Which side of a cube a direction points to, numbered as `Reflections.origins` is. */
const sideOf = (d: Vec3): THREE.Node<'int'> => {
  const a = d.abs();
  const alongX = a.x.greaterThanEqual(a.y).and(a.x.greaterThanEqual(a.z));
  const x = d.x.greaterThan(0).select(int(0), int(1));
  const y = d.y.greaterThan(0).select(int(2), int(3));
  const z = d.z.greaterThan(0).select(int(4), int(5));
  return alongX.select(x, a.y.greaterThanEqual(a.z).select(y, z)) as THREE.Node<'int'>;
};

/** Light arriving from the street, found by following each reflected ray through the distances that the cube map holds. */
class Surroundings extends THREE.TempNode<'vec3'> {
  static get type(): string {
    return 'Surroundings';
  }

  constructor(private readonly cube: THREE.CubeTexture, private readonly size: number, private readonly origins: ReturnType<typeof uniformArray<'vec3'>>, private readonly ground: Float, private readonly steps: number) {
    super('vec3');
  }

  /** The direction to look up in the cube map for a ray leaving this point of the car towards `ray`. */
  private aim(ray: Vec3): Vec3 {
    return Fn(() => {
      const from = positionWorld;
      const drop = from.y.sub(this.ground).max(0.02);
      const down = drop.div(ray.y.negate().max(1e-3)).min(REACH);
      const start = from.add(ray.mul(down)).sub(this.origins.element(sideOf(ray)));
      const aim = ray.y.lessThan(-0.005).select(start.normalize(), ray).toVar();
      Loop({ start: 0, end: this.steps, type: 'int', condition: '<' }, () => {
        const offset = from.sub(this.origins.element(sideOf(aim))).toVar();
        const distance = cubeTexture(this.cube, aim).level(float(1.5)).a;
        const along = offset.dot(ray).toVar();
        const further = along.mul(along).sub(offset.dot(offset)).add(distance.mul(distance)).max(0).sqrt().sub(along).max(0.01);
        aim.assign(offset.add(ray.mul(further)).normalize());
      });
      return aim;
    })() as unknown as Vec3;
  }

  override setup(builder: THREE.NodeBuilder): THREE.Node {
    const asked = builder.context as Asked;
    if (!asked.getUV || !asked.getTextureLevel) throw new Error('The surroundings can only light a physical material');
    const ray = asked.getUV(this, builder);
    const rough = asked.getTextureLevel(this);
    const { roughness, clearcoat } = builder.material as THREE.MeshPhysicalNodeMaterial;
    const mirror = rough === (clearcoatRoughness as unknown as Float) || (clearcoat === 0 && roughness < MIRROR);
    if (!mirror) return pmremTexture(this.cube, ray, rough);
    // Neighbouring pixels say how much of the street is squeezed into this one.
    const spread = ray.dFdx().length().max(ray.dFdy().length()).max(rough.mul(rough));
    const level = spread.mul(this.size / 2).max(1).log2();
    return cubeTexture(this.cube, this.aim(ray)).level(level).rgb;
  }
}
