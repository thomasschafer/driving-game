import * as THREE from 'three/webgpu';
import { Break, clearcoatRoughness, cubeTexture, Discard, float, Fn, If, int, Loop, mix, mrt, output, pmremTexture, positionView, positionWorld, uniform, uniformArray, vec3, vec4 } from 'three/tsl';

type Vec3 = THREE.Node<'vec3'>;
type Float = THREE.Node<'float'>;

/** What a physical material tells the node that it takes its reflections from. */
interface Asked {
  readonly getUV?: (node: THREE.Node, builder: THREE.NodeBuilder) => Vec3;
  readonly getTextureLevel?: (node: THREE.Node) => Float;
}

/** Surfaces smoother than this reflect the cube map itself, and rougher ones a blurred copy. */
const MIRROR = 0.2;
/**
 * Nearness is read from a copy of the cube map this many pixels to a side. That smooths the jumps at the edges of things, so
 * that reflections bend a little there instead of tearing. Flat walls and roads keep their shape, as nearness changes evenly
 * across them.
 */
const SMOOTH = 48;
/** How many times a guess at where a ray lands is corrected. */
const GUESSES = 3;
/** Walking a ray: how many strides, how long the first is in metres, and how much each grows, which reaches about 175 m. */
const STRIDES = 14;
const FIRST_STRIDE = 0.3;
const STRIDE = 1.5;
const CLOSINGS = 3;
/** Rays towards the road are followed at most this far to begin with, in metres. */
const REACH = 60;

/** Keeps whatever is already in the picture's alpha, where reflections store nearness, when something see-through is drawn over it. */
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

/** Where a material keeps a node that says which of its pixels reflections leave out, as things thinner than a pixel of the cube map break up into dashes. */
export const UNSEEN = 'unseenInReflections';

/** The brightest thing that reflections hold. A window that catches the sun is thousands of times brighter, and would light up the whole street once blurred. */
const BRIGHTEST = 8;

/** A surface's colour with its nearness, which is one over its distance in metres, or with its own opacity if it's see-through, as blending needs that. */
const withNearness = Fn((_: unknown, builder: THREE.NodeBuilder) => {
  const unseen = builder.material?.userData[UNSEEN] as THREE.Node<'bool'> | undefined;
  if (unseen) Discard(unseen);
  return builder.material?.transparent ? output : vec4(output.rgb.min(BRIGHTEST), positionView.length().reciprocal());
});

/**
 * Live reflections: a cube map of the street around the car, redrawn one face per frame. Its alpha holds how near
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
  private readonly outputs = mrt({ output: withNearness() });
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

  /**
   * The surroundings as an `envNode` for the car's materials. `walk` follows each ray more
   * carefully, and `clear` gives the share of the light along a ray that the car itself doesn't stop.
   */
  near(walk: boolean, clear?: (ray: Vec3) => Float): THREE.Node {
    return new Surroundings(this.target.texture as THREE.CubeTexture, this.size, uniformArray(this.origins, 'vec3'), this.ground, walk, clear);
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
    // Three.js would otherwise shrink all six faces again after each one is drawn.
    const { backend } = renderer as unknown as { backend: { get(texture: THREE.Texture): { mipmapLayers?: Set<number> } } };
    backend.get(this.target.texture).mipmapLayers = new Set([this.face]);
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

  constructor(private readonly cube: THREE.CubeTexture, private readonly size: number, private readonly origins: ReturnType<typeof uniformArray<'vec3'>>, private readonly ground: Float, private readonly walk: boolean, private readonly clear?: (ray: Vec3) => Float) {
    super('vec3');
  }

  /** From where the cube map was drawn on the side that `way` points to, to a point. */
  private seen(point: Vec3, way: Vec3): Vec3 {
    return point.sub(this.origins.element(sideOf(way)));
  }

  /** How near the cube map's picture is in a direction, as one over its distance. */
  private nearness(way: Vec3): Float {
    return cubeTexture(this.cube, way).level(float(Math.log2(this.size / SMOOTH))).a;
  }

  /**
   * The direction to look up in the cube map for a ray leaving this point of the car, guessing where it lands and correcting
   * the guess a few times. It's cheap, but bends things that are very close by.
   */
  private guessed(ray: Vec3): Vec3 {
    return Fn(() => {
      const from = positionWorld;
      const drop = from.y.sub(this.ground).max(0.02);
      const down = drop.div(ray.y.negate().max(1e-3)).min(REACH);
      const landing = this.seen(from.add(ray.mul(down)), ray);
      const aim = ray.y.lessThan(-0.005).select(landing.normalize(), ray).toVar();
      Loop({ start: 0, end: GUESSES, type: 'int', condition: '<' }, () => {
        const offset = this.seen(from, aim).toVar();
        const distance = this.nearness(aim).max(1e-4).reciprocal();
        const along = offset.dot(ray).toVar();
        const further = along.mul(along).sub(offset.dot(offset)).add(distance.mul(distance)).max(0).sqrt().sub(along).max(0.01);
        aim.assign(offset.add(ray.mul(further)).normalize());
      });
      return aim;
    })() as unknown as Vec3;
  }

  /** The same, found by walking along the ray in longer and longer strides until it goes behind something, then closing in on where. */
  private walked(ray: Vec3): Vec3 {
    return Fn(() => {
      const from = positionWorld;
      /** Above 0 once the ray is behind what the picture shows. It changes smoothly along the ray, which closing in relies on. */
      const past = (t: Float): Float => {
        const point = this.seen(from.add(ray.mul(t)), this.seen(from.add(ray.mul(t)), ray)).toVar();
        return this.nearness(point).sub(point.length().reciprocal());
      };
      const near = float(0).toVar();
      const far = float(0).toVar();
      const before = float(-1).toVar();
      const after = float(-1).toVar();
      Loop({ start: 0, end: STRIDES, type: 'int', condition: '<' }, () => {
        far.assign(near.mul(STRIDE).add(FIRST_STRIDE));
        after.assign(past(far));
        If(after.greaterThan(0), () => {
          Break();
        });
        near.assign(far);
        before.assign(after);
      });
      const aim = vec3(ray).toVar();
      If(after.greaterThan(0), () => {
        const t = far.toVar();
        Loop({ start: 0, end: CLOSINGS, type: 'int', condition: '<' }, () => {
          t.assign(mix(near, far, before.div(before.sub(after)).clamp(0.02, 0.98)));
          const now = past(t).toVar();
          If(now.greaterThan(0), () => {
            far.assign(t);
            after.assign(now);
          }).Else(() => {
            near.assign(t);
            before.assign(now);
          });
        });
        t.assign(mix(near, far, before.div(before.sub(after)).clamp()));
        const end = from.add(ray.mul(t));
        aim.assign(this.seen(end, this.seen(end, ray)).normalize());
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
    const aim = (this.walk ? this.walked(ray) : this.guessed(ray)).toVar();
    const spread = aim.dFdx().length().max(aim.dFdy().length()).max(rough.mul(rough));
    const level = spread.mul(this.size / 2).max(1).log2();
    const light = cubeTexture(this.cube, aim).level(level).rgb;
    return this.clear ? light.mul(this.clear(ray)) : light;
  }
}
