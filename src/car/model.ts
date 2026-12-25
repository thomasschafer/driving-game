import * as THREE from 'three/webgpu';
import { attribute, float, mix, modelWorldMatrix, mx_noise_float, normalView, positionGeometry, positionViewDirection, positionWorld, uniform, uniformArray, uv, vec2, vec3 } from 'three/tsl';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';
import { DETAIL_LAYER, SHADOW_LAYER } from '../render/layers';
import { LacqueredMaterial } from '../render/lacquer';
import type { Quality } from '../quality';
import type { Reflections } from '../render/reflections';
import type { Ground } from '../world/ground';
import type { CarSpec } from './spec';
import type { Vehicle } from './vehicle';

/** Lamp brightness when just lit, and when braking. */
const TAIL_LEVEL = 0.38;
const BRAKE_LEVEL = 2.6;
const FLASHES_PER_SECOND = 1.45;
/** Seconds that the hazard lights stay on after a crash or an emergency stop. */
const HAZARD_TIME = 5;

const BLADES = 9;
/** The most of the paint's colour that road film hides, and what colour it is. */
const FILM = 0.26;
const DUST = vec3(0.115, 0.103, 0.088);
/** A road sheet's place in the drawing order: after the markings and covers on the road, which are see-through too. */
const OVER_ROAD = 1;
/** How far apart a road sheet's points are, how far it's raised off the road, and how high a step it has to get over, in metres. */
const SHEET_CELL = 0.2;
const SHEET_CLEARANCE = 0.012;
const KERB = 0.13;
/** Cells of metal flake to a metre. */
const FLAKES = 1100;
/** How far a tyre's sidewall swells at the road, and how far the hub sinks, in metres. */
const BULGE = 0.009;
const SINK = 0.009;

/** How far a wheel may turn between frames, in radians, before its blades are drawn as a smear. Beyond this they'd seem to jump. */
const SMEAR_FROM = 0.13;

type Glow = ReturnType<typeof uniform<'float', number>>;
type Float = THREE.Node<'float'>;
type Vec2 = THREE.Node<'vec2'>;

/** How brightly each kind of lamp is lit. */
interface Lamps {
  readonly tail: Glow;
  /** 0 to 1. */
  readonly brake: Glow;
  readonly reverse: Glow;
  readonly left: Glow;
  readonly right: Glow;
}

/** Coverage of a line of half-width `half` at distance `d`, that fades instead of breaking up when it's thinner than a pixel. */
const thin = (d: Float, half: number): Float => {
  const pixel = d.fwidth().max(1e-5);
  const soft = pixel.max(half);
  return d.abs().smoothstep(soft.mul(0.5), soft.mul(1.5)).oneMinus().mul(float(half).div(soft).min(1));
};

const fromSegment = (p: Vec2, [ax, ay]: readonly [number, number], [bx, by]: readonly [number, number]): Float => {
  const [dx, dy] = [bx - ax, by - ay];
  const from = p.sub(vec2(ax, ay));
  const along = from.dot(vec2(dx, dy)).div(dx * dx + dy * dy).clamp(0, 1);
  return from.sub(vec2(dx, dy).mul(along)).length();
};

/** Distance out from the centre line and height, which left and right share. */
const across = vec2(positionGeometry.z.abs(), positionGeometry.y);
const behind = positionGeometry.x.lessThan(0).select(1, 0);

/** Distance from the tail lamps' main light guide, seen from behind. */
const fromGuide = (): Float => {
  const path = [[0.643, 1.165], [0.748, 1.159], [0.772, 0.927], [0.46, 0.932]] as const;
  return fromSegment(across, path[0], path[1]).min(fromSegment(across, path[1], path[2])).min(fromSegment(across, path[2], path[3]));
};

/** Sipes and shoulder blocks round the tread, and a faint band of lettering on the sidewalls. */
function tread<M extends THREE.MeshPhysicalNodeMaterial>(m: M): M {
  const at = positionGeometry;
  const radius = at.xy.length();
  const angle = at.y.atan(at.x);
  const across = at.z.abs();
  const crown = radius.smoothstep(0.366, 0.373);
  const sipe = angle.mul(72 / (2 * Math.PI)).add(across.mul(9)).fract().sub(0.5).abs().smoothstep(0.34, 0.44).mul(across.smoothstep(0.034, 0.042));
  const letters = mx_noise_float(vec3(angle.mul(38), radius.mul(30), at.z.sign())).smoothstep(0.05, 0.12)
    .mul(radius.sub(0.326).abs().smoothstep(0.008, 0.011).oneMinus()).mul(angle.mul(1).sin().abs().smoothstep(0.75, 0.8));
  m.colorNode = mix(vec3(0.021, 0.0205, 0.0195), vec3(0.002), sipe.mul(crown)).add(vec3(0.008).mul(letters.mul(crown.oneMinus()))).add(crown.mul(0.012));
  return m;
}

/** From occlusion.py: the share of outside light that reaches each point past the rest of the car, how dusty it gets, and how much the car mirrors itself there, for a camera behind it and for one that has swung round to that side. */
const baked = attribute<'vec4'>('color', 'vec4');

/** Road film, thicker in some places than others if it's `patchy`. */
const film = (patchy: boolean): Float => {
  if (!patchy) return baked.y.mul(0.62 * FILM);
  const patches = mx_noise_float(positionGeometry.mul(vec3(2.3, 5, 2.3))).mul(0.5).add(mx_noise_float(positionGeometry.mul(vec3(11, 17, 11))).mul(0.3)).add(0.62);
  return baked.y.mul(patches).clamp(0, 1).mul(FILM);
};

/** A share of the paint's flakes that catch the light, a different set for every small cell of the surface. They even out before they get smaller than a pixel. */
const sparkle = (): Float => {
  const at = positionGeometry.mul(FLAKES);
  const cell = at.floor();
  const chance = cell.dot(vec3(12.9898, 78.233, 37.719)).sin().mul(43758.5453).fract();
  const seen = at.fwidth().length().smoothstep(0.5, 1.6).oneMinus();
  return chance.pow(6).mul(2.6).add(0.63).sub(1).mul(seen).add(1);
};

/** Light on a wheel, less where the arch and the underside are close: on top of the tyre and behind it. `road` is the ground's height. */
const inArch = (road: Float): Float => {
  const up = positionWorld.y.sub(road);
  const inwards = positionGeometry.z.smoothstep(-0.13, 0.10);
  return up.smoothstep(0.34, 0.74).mul(inwards.mul(0.45).add(0.45)).add(inwards.mul(0.5)).oneMinus().clamp(0.06, 1);
};

/** The tyre swells where the car's weight presses it on to the road. */
function pressed(): THREE.Node<'vec3'> {
  const at = positionGeometry;
  const down = vec3(0, -1, 0).mul(modelWorldMatrix.toMat3()).normalize();
  const radius = at.xy.length();
  const near = at.xy.div(radius).dot(down.xy).smoothstep(0.86, 1);
  const wall = radius.smoothstep(0.268, 0.325).mul(radius.smoothstep(0.345, 0.385).oneMinus());
  return at.add(vec3(0, 0, at.z.sign().mul(near.mul(wall).mul(BULGE))));
}

/** Leaves out what the spoiler hides from the back window, whose reflections would otherwise show sky there. `ahead` is the way the car points. */
const underSpoiler = (ahead: THREE.Node<'vec3'>) => (ray: THREE.Node<'vec3'>): Float => {
  const { x, y, z } = positionGeometry;
  const climb = float(1.605).sub(y);
  const reaches = x.add(ray.dot(ahead).mul(climb.div(ray.y.max(0.02))));
  const edge = z.abs().div(0.6).pow(2.5).mul(0.07).sub(2.4);
  const hidden = reaches.smoothstep(edge.sub(0.012), edge.add(0.012)).mul(x.smoothstep(-2.08, -2.12)).mul(climb.smoothstep(0, 0.02)).mul(ray.y.smoothstep(0, 0.05));
  return hidden.mul(0.94).oneMinus();
};

/** How bright the car's own bodywork is next to the street that it hides from a reflection. */
const OWN_SHADE = 0.14;

/** Darkens reflections where the car would see itself. `swing` is how far round to its left the camera is from straight behind, in radians. */
const ownReflection = (swing: Float): Float => {
  const round = swing.abs();
  const near = positionGeometry.z.mul(swing).lessThan(0).select(round.smoothstep(0.15, 0.4), 0);
  const known = round.smoothstep(0.9, 1.3).oneMinus();
  return mix(baked.z, baked.w, near).mul(known).mul(1 - OWN_SHADE).oneMinus();
};

function materials(surroundings: Reflections, walk: boolean, ahead: THREE.Node<'vec3'>, swing: Float, gaze: Float, lamps: Lamps, smear: Glow, road: Float, detailed: boolean): Record<string, THREE.Material> {
  const own = ownReflection(swing);
  const reflections = surroundings.near(walk, () => own);
  const make = (options: THREE.MeshPhysicalNodeMaterialParameters) => {
    const m = new LacqueredMaterial(options);
    m.envNode = reflections;
    m.aoNode = baked.x;
    return m;
  };
  const wheel = <M extends THREE.MeshPhysicalNodeMaterial>(m: M): M => {
    m.aoNode = baked.x.mul(inArch(road));
    return m;
  };
  /** Light bounces about in the cabin, which the baked shade leaves out. */
  const inside = <M extends THREE.MeshPhysicalNodeMaterial>(m: M): M => {
    m.aoNode = baked.x.sqrt();
    return m;
  };
  const plain = (colour: number, rough: number, metal = 0) => make({ color: colour, roughness: rough, metalness: metal });

  const dirt = film(detailed);
  const paint = make({ clearcoat: 1 });
  const facing = normalView.dot(positionViewDirection).abs();
  // Metal flakes lie flat in the paint, so it's bright face-on and deepens as it turns away.
  const metal = mix(vec3(0.0055, 0.0105, 0.026), vec3(0.0225, 0.045, 0.105), facing.pow(1.5));
  // The tailgate's edge across the roof is thinner than a pixel from most places, so it's drawn and not modelled.
  const seam = thin(positionGeometry.x.add(2.1).add(across.x.div(0.6).pow(3).mul(0.1)), 0.003).mul(across.y.smoothstep(1.6, 1.61)).mul(0.9).oneMinus();
  paint.colorNode = mix(detailed ? metal.mul(sparkle()) : metal, DUST, dirt).mul(seam);
  paint.metalnessNode = dirt.oneMinus().mul(0.72);
  paint.roughnessNode = mix(float(0.36), float(0.85), dirt);
  paint.clearcoatNode = dirt.mul(0.9).oneMinus().mul(seam);
  paint.clearcoatRoughnessNode = dirt.mul(0.12).add(0.02);

  // Hard braking throws a little red on to the paint round the lamps.
  const lampLight = across.sub(vec2(0.7, 1.0)).length().div(0.26).pow(2).add(1).reciprocal();
  paint.emissiveNode = vec3(0.011, 0.0002, 0.0004).mul(lampLight).mul(lamps.brake).mul(positionGeometry.x.smoothstep(-2.2, -2.45));

  const atBack = surroundings.near(walk, (ray) => underSpoiler(ahead)(ray).min(own));
  // Black behind glass or lacquer, so only the top surface shines.
  const gloss = make({ specularIntensity: 0, clearcoat: 1 });
  gloss.envNode = atBack;
  gloss.colorNode = mix(vec3(0.0016), DUST, dirt.mul(0.18));
  gloss.roughnessNode = float(1);
  gloss.clearcoatNode = dirt.mul(0.5).oneMinus();
  gloss.clearcoatRoughnessNode = dirt.mul(0.12).add(0.015);
  /** Clear or tinted, with reflections that stay at full strength however clear it is. */
  const glass = (opacity: Float | number, colour = 0x040706) => {
    const m = make({ color: colour, roughness: 1, specularIntensity: 0, clearcoat: 1, clearcoatRoughness: 0.02, transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor });
    m.envNode = atBack;
    m.opacityNode = typeof opacity === 'number' ? float(opacity) : opacity;
    return m;
  };
  /** A clear moulding that glows from within: brightest where it's seen face on, and deeper in colour towards its edges. */
  const lamp = (unlit: number, [r, g, b]: readonly [number, number, number], glow: Float | number) => {
    const m = make({ color: unlit, roughness: 0.16, clearcoat: 1, clearcoatRoughness: 0.05 });
    const core = normalView.dot(positionViewDirection).clamp().pow(1.6);
    m.emissiveNode = mix(vec3(r * 0.35, g * 0.12, b * 0.12), vec3(r, g, b), core).mul(typeof glow === 'number' ? float(glow) : glow);
    return m;
  };
  const brakes = lamp(0, [1, 0.018, 0.05], lamps.brake.mul(BRAKE_LEVEL));
  brakes.specularIntensity = 0;
  brakes.envNode = atBack;
  // The strip at the top of the back window is a very dark red when it's off; the lenses in the tail lamps are nearly clear.
  brakes.colorNode = mix(vec3(0.012, 0.004, 0.004), vec3(0.02, 0.0008, 0.001), positionGeometry.y.smoothstep(1.4, 1.45));
  const side = positionGeometry.z.lessThan(0).select(lamps.left, lamps.right);
  const housing = make({ roughness: 0.45, specularIntensity: 0.4 });
  const ribs = positionGeometry.y.div(0.0042).fract().sub(0.5).abs().smoothstep(0.2, 0.4);
  housing.colorNode = mix(vec3(0.0035), vec3(0.013, 0.0125, 0.013), ribs);
  housing.emissiveNode = vec3(1, 0.012, 0.03).mul(fromGuide().div(-0.0075).exp()).mul(0.16).mul(lamps.tail).mul(behind);

  const rubber = make({ color: 0x0b0b0c, roughness: 0.78, specularIntensity: 0.45 });
  const tyre = wheel(tread(make({ roughness: 0.9, specularIntensity: 0.28 })));
  if (detailed) tyre.positionNode = pressed();
  const bright = plain(0xe6e8ea, 0.36, 1);
  const blade = wheel(plain(0xc9ccd0, 0.27, 1));
  // Shared with the part that casts the shadow, whose colour is never seen.
  const gap = make({ color: 0x010101, roughness: 1, specularIntensity: 0 });
  gap.shadowSide = THREE.DoubleSide;
  return {
    paint, gloss, glass: glass(0.36), glass_dark: glass(rearWindow()), lens: glass(0.1, 0x020202),
    chrome: plain(0xd4d6da, 0.13, 1), trim: rubber, wiper: rubber, gap, shadow: gap, mirror: mirrorGlass(plain(0xffffff, 0.02, 1)),
    lining: plain(0x2b2b2c, 0.95), cloth: inside(plain(0xa3a5a0, 0.8)), lamp_dark: housing, satin: make({ color: 0x0c0c0d, roughness: 0.34, specularIntensity: 0.5 }),
    tail_glow: lamp(0x2a0205, [1, 0.018, 0.05], lamps.tail), brake_glow: brakes,
    indicator: lamp(0x3a3836, [1, 0.3, 0.012], side.mul(5)), reverse: lamp(0x55575a, [1, 0.98, 0.93], lamps.reverse.mul(5)),
    head_glow: lamp(0x9a9c9e, [1, 0.97, 0.92], 2.6), reflector: make({ color: 0x5c0406, roughness: 0.15, clearcoat: 1 }),
    screen: screens(make({ color: 0x050607, roughness: 0.12 })),
    plate_rear: plain(0xe3b51a, 0.4), plate_front: plain(0xe8e8e4, 0.4), plate_text: plain(0x050505, 0.5),
    tyre, rim_black: wheel(make({ color: 0x08080a, roughness: 0.2, clearcoat: 1 })), rim_bright: bright, blade, rim_blur: wheel(smeared(make({ transparent: true }), smear)),
    disc: wheel(plain(0x77787a, 0.4, 1)), driver: inside(person(plain(0, 0.85), gaze)),
  };
}

/** Opacity of the privacy glass. The back window also has heating lines, and dots where its black border fades out. */
function rearWindow(): Float {
  const [y, up] = [across.x, across.y];
  const floor = y.smoothstep(0.1, 0.2).oneMinus().mul(0.04).add(1.265);
  const inside = floor.sub(up).max(up.sub(1.472)).max(y.sub(up.sub(1.334).mul(-0.17).add(0.494)));
  const pitch = 0.0055;
  const cell = vec2(y, up).div(pitch);
  const spot = cell.sub(cell.floor()).sub(0.5).length().mul(pitch);
  const size = inside.div(0.017).add(1).clamp(0, 1).mul(0.0036);
  const blur = across.fwidth().length().max(0.0004);
  const dots = spot.sub(size).div(blur).add(0.5).clamp().oneMinus().mul(inside.greaterThan(-0.017).select(1, 0));
  const lines = thin(up.div(0.0182).fract().sub(0.5).mul(0.0182), 0.0005).mul(inside.lessThan(-0.008).select(0.6, 0));
  const back = mix(float(0.76), float(1), dots.max(lines));
  return positionGeometry.x.lessThan(-2.1).select(back, float(0.9));
}

/** Door mirrors show the flank of the car itself along their inner edge, which the live reflections leave out. */
function mirrorGlass<M extends THREE.MeshPhysicalNodeMaterial>(m: M): M {
  const flank = across.x.sub(across.y.sub(1.25).mul(0.35)).smoothstep(0.975, 0.985);
  m.colorNode = mix(vec3(0.05, 0.075, 0.13), vec3(0.42, 0.45, 0.47), flank);
  return m;
}

/** Dark hair and a navy jacket. `gaze` is how far round to the left they're looking, in radians. */
function person<M extends THREE.MeshPhysicalNodeMaterial>(m: M, gaze: Float): M {
  const { x, y, z } = positionGeometry;
  const neck = vec2(-0.215, 0.385);
  const turn = gaze.mul(y.smoothstep(1.16, 1.26));
  const [c, s] = [turn.cos(), turn.sin()];
  const from = vec2(x, z).sub(neck);
  m.positionNode = vec3(from.x.mul(c).add(from.y.mul(s)).add(neck.x), y, from.y.mul(c).sub(from.x.mul(s)).add(neck.y));
  const hair = y.sub(1.36).add(x.add(0.205).mul(-0.55)).smoothstep(-0.006, 0.006);
  const hands = x.smoothstep(0.375, 0.38);
  const body = mix(vec3(0.014, 0.017, 0.026), vec3(0.34, 0.19, 0.13), y.smoothstep(1.17, 1.175).max(hands));
  m.colorNode = mix(body, vec3(0.018, 0.012, 0.009), hair);
  return m;
}

/** Dim rows of icons. */
function screens<M extends THREE.MeshPhysicalNodeMaterial>(m: M): M {
  const at = vec2(positionGeometry.z, positionGeometry.y).div(0.042);
  const icon = at.sub(at.floor()).sub(0.5).length().smoothstep(0.26, 0.2);
  const tint = mx_noise_float(vec3(at.floor(), 3)).mul(0.5).add(0.5);
  m.emissiveNode = vec3(0.012, 0.016, 0.024).add(mix(vec3(0.1, 0.3, 0.6), vec3(0.5, 0.45, 0.4), tint).mul(icon).mul(0.35));
  return m;
}

/** The blades spread over the angle that they turn through in a frame, as a camera's shutter would record them. */
function smeared<M extends THREE.MeshPhysicalNodeMaterial>(m: M, smear: Glow): M {
  const at = positionGeometry.xy;
  const radius = at.length();
  const pitch = (2 * Math.PI) / BLADES;
  // Each blade lies between these distances from its own radius; the inner end is cut at an angle.
  const from = float(-0.033);
  const to = mix(float(0.031), radius.sub(0.146).mul(1.035).add(0.031).max(-0.033), radius.lessThan(0.146).select(1, 0));
  const start = from.div(radius).atan();
  const wide = to.div(radius).atan().sub(start).max(0);
  const angle = at.x.atan(at.y).sub(start).add(pitch * BLADES);
  const covered = (a: Float) => a.div(pitch).floor().mul(wide).add(a.mod(pitch).min(wide));
  const share = covered(angle.add(smear.mul(0.5))).sub(covered(angle.sub(smear.mul(0.5)))).div(smear.max(0.01)).clamp();
  m.colorNode = mix(vec3(0.004), vec3(0.52, 0.54, 0.57), share);
  m.metalnessNode = share;
  m.roughnessNode = mix(float(0.35), float(0.25), share);
  m.opacityNode = share.oneMinus().mul(smear.smoothstep(0.1, 0.6).mul(0.85).oneMinus()).oneMinus();
  return m;
}

/** A flat patch of shading that follows the road under it, over kerbs and cambers. Its materials should work from how far ahead and aside they are. */
class RoadSheet {
  readonly mesh: THREE.Mesh;
  private readonly points: THREE.BufferAttribute;
  private readonly corners: readonly (readonly [ahead: number, aside: number])[];
  private readonly heights: Float32Array;
  private readonly columns: number;

  /** `middle` is how far ahead of the car's centre of mass its middle is. */
  constructor(length: number, width: number, middle: number, material: THREE.MeshBasicNodeMaterial) {
    const [across, along] = [Math.ceil(length / SHEET_CELL), Math.ceil(width / SHEET_CELL)];
    this.columns = across + 1;
    const geometry = new THREE.PlaneGeometry(length, width, across, along).rotateX(-Math.PI / 2);
    const at = (this.points = geometry.getAttribute('position') as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
    this.corners = Array.from({ length: at.count }, (_, i) => [at.getX(i) + middle, -at.getZ(i)] as const);
    this.heights = new Float32Array(at.count);
    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.position.x = middle;
    this.mesh.renderOrder = OVER_ROAD;
  }

  /** Lies on the ground round a car at a place, given relative to the height `z`. */
  settle(ground: Ground, { x, y, z, heading }: Vehicle): void {
    const [c, s] = [Math.cos(heading), Math.sin(heading)];
    const { heights, columns, corners } = this;
    corners.forEach(([ahead, aside], i) => (heights[i] = ground.heightOr(x + ahead * c - aside * s, y + ahead * s + aside * c, z) - z));
    // The highest of each point and its neighbours, or kerbs would poke through between the points.
    corners.forEach((_, i) => {
      const column = i % columns;
      const beside = [column > 0 ? heights[i - 1]! : -Infinity, column < columns - 1 ? heights[i + 1]! : -Infinity, heights[i - columns] ?? -Infinity, heights[i + columns] ?? -Infinity];
      this.points.setY(i, Math.max(heights[i]!, Math.min(Math.max(...beside), heights[i]! + KERB)) + SHEET_CLEARANCE);
    });
    this.points.needsUpdate = true;
  }
}

/** The visible car, posed from the physics each frame. */
export class CarModel {
  readonly root = new THREE.Group();
  /** Everything but the shading on the road, which the car's reflections need to show too. */
  readonly solid = new THREE.Group();
  private readonly body = new THREE.Group();
  private readonly wheels: { steer: THREE.Group; spin: THREE.Object3D; index: number }[] = [];
  private readonly blades: THREE.Object3D[] = [];
  private readonly blurs: THREE.Object3D[] = [];
  private readonly shade: RoadSheet;
  private readonly spill: RoadSheet;
  private readonly lamps: Lamps = { tail: uniform(TAIL_LEVEL), brake: uniform(0), reverse: uniform(0), left: uniform(0), right: uniform(0) };
  private readonly smear = uniform(0);
  /** Which way the sun is along and across the car, and how firmly each wheel is on the road, from 0 to 1. */
  private readonly sunwards = uniform(new THREE.Vector2());
  private readonly resting = [1, 1, 1, 1];
  private readonly road = uniform(0);
  private readonly ahead = uniform(new THREE.Vector3(1, 0, 0));
  private readonly swing = uniform(0).onRenderUpdate(({ camera }) => {
    if (!camera) throw new Error('The car is being drawn without a camera');
    const [x, z] = [camera.position.x - this.root.position.x, camera.position.z - this.root.position.z];
    const ahead = this.ahead.value;
    return Math.atan2(x * ahead.z - z * ahead.x, -(x * ahead.x + z * ahead.z));
  });
  private readonly gaze = uniform(0);
  private readonly turning = { side: 0, since: 0 };
  private hazardsUntil = 0;
  private lastSpeed = 0;

  private constructor(private readonly spec: CarSpec, private readonly sun: THREE.Vector3, private readonly ground: Ground) {
    this.shade = CarModel.underside(spec, this.sunwards, uniformArray(this.resting, 'float'));
    this.spill = this.lampSpill();
    this.solid.add(this.body);
    this.root.add(this.solid, this.shade.mesh, this.spill.mesh);
    this.spill.mesh.layers.set(DETAIL_LAYER);
  }

  /** Light on the road behind: red from the brake lamps, and white from the reversing ones. */
  private lampSpill(): RoadSheet {
    const [length, width] = [2.6, 3.4];
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, polygonOffset: true, polygonOffsetFactor: -5, polygonOffsetUnits: -5 });
    const at = uv().sub(vec2(0.92, 0.5)).mul(vec2(length, width));
    const lampAt = (z: number) => at.sub(vec2(0, z)).length().div(0.62).pow(2).add(1).pow(-2);
    const edge = uv().sub(0.5).abs().mul(2).oneMinus().smoothstep(0, 0.3);
    const colour = vec3(0.032, 0.0008, 0.0014).mul(this.lamps.brake).add(vec3(0.030, 0.029, 0.026).mul(this.lamps.reverse));
    material.colorNode = colour.mul(lampAt(0.68).add(lampAt(-0.68))).mul(edge.x.mul(edge.y));
    return new RoadSheet(length, width, -2.62 - length * 0.38 + this.spec.cgToFront - this.spec.wheelbase / 2 - 0.1, material);
  }

  /**
   * The car hides the sky from the road under and around it, which the live shadows (sunlight only) don't show. `sun` points
   * towards the sun: on that side, sunlight on the road drowns this out.
   */
  private static underside(spec: CarSpec, sunwards: THREE.Node<'vec2'>, resting: ReturnType<typeof uniformArray<'float'>>): RoadSheet {
    const reach = 1.1;
    const [length, width] = [spec.length + reach * 2, spec.width + reach * 2];
    const middle = spec.cgToFront - spec.wheelbase / 2 - 0.1;
    const material = new THREE.MeshBasicNodeMaterial({ color: 0x000000, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 });
    const at = positionGeometry.xz;
    const corner = 0.4;
    const past = at.abs().sub(vec2(spec.length / 2 - 0.12 - corner, spec.width / 2 - 0.06 - corner));
    const distance = past.max(0).length().add(past.x.max(past.y).min(0)).sub(corner);
    const share = (d: Float, height: number) => d.div(d.mul(d).add(height * height).sqrt()).oneMinus().mul(0.5);
    const lee = at.normalize().dot(sunwards).smoothstep(-0.4, 0.5).oneMinus().mul(0.75).add(0.25);
    const edge = at.abs().div(vec2(length / 2, width / 2));
    const beside = share(distance.max(0), 0.75).mul(edge.x.max(edge.y).smoothstep(0.75, 1).oneMinus());
    const beneath = share(distance.negate().max(0), 0.17).oneMinus();
    const body = distance.lessThan(0).select(beneath.mul(mix(lee, float(1), distance.negate().smoothstep(0, 0.3))), beside.mul(lee));
    let clear: Float = body.mul(resting.element(0).add(resting.element(1)).add(resting.element(2)).add(resting.element(3)).mul(0.25)).oneMinus();
    for (let i = 0; i < 4; i++) {
      const along = (i < 2 ? spec.cgToFront : spec.cgToFront - spec.wheelbase) - middle;
      const hub = vec2(along, ((i % 2 === 0 ? -1 : 1) * spec.track) / 2);
      const gap = at.sub(hub).abs().sub(vec2(0.07, 0.10)).max(0).length();
      clear = clear.mul(gap.div(-0.075).exp().mul(0.92).mul(resting.element(i)).oneMinus());
    }
    material.opacityNode = clear.oneMinus().min(0.98);
    return new RoadSheet(length, width, middle, material);
  }

  static async load(assets: Assets, spec: CarSpec, surroundings: Reflections, sun: THREE.Vector3, ground: Ground, quality: Quality): Promise<CarModel> {
    const file = quality.carModel;
    const { scene } = await assets.model(file);
    scene.updateMatrixWorld(true);
    const car = new CarModel(spec, sun, ground);
    const library = materials(surroundings, quality.reflectionWalk, car.ahead, car.swing, car.gaze, car.lamps, car.smear, car.road, quality.carDetail);
    /** One part of the model at its real size, so that materials can work in metres. */
    const part = (name: string): THREE.Group => {
      const node = scene.getObjectByName(name);
      if (!node) throw new Error(`${file} has no ${name}`);
      const group = new THREE.Group();
      node.traverse((o) => {
        if (!(o instanceof THREE.Mesh)) return;
        const surface = (o.material as THREE.Material).name;
        const material = library[surface];
        if (!material) throw new Error(`No material for "${surface}" in ${file}`);
        const mesh = new THREE.Mesh(dequantised(o.geometry as THREE.BufferGeometry, o.matrixWorld), material);
        mesh.receiveShadow = true;
        mesh.name = surface;
        // Glass goes over whatever lies on the road beyond it.
        if (material.transparent) mesh.renderOrder = OVER_ROAD + 1;
        group.add(mesh);
      });
      return group;
    };
    const body = part('body');
    const wheel = part('wheel');
    wheel.add(part('wheel_blur'));
    const hub = part('hub');
    // The model's origin is mid-wheelbase; the physics works from the centre of mass.
    body.position.x = spec.cgToFront - spec.wheelbase / 2;
    car.body.add(body);
    // One low-detail part casts the whole car's shadow, and only the shadow maps draw it.
    const caster = part('shadow');
    caster.position.copy(body.position);
    caster.traverse((o) => {
      o.layers.set(SHADOW_LAYER);
      o.castShadow = true;
      o.receiveShadow = false;
    });
    car.body.add(caster);
    for (let index = 0; index < 4; index++) {
      const steer = new THREE.Group();
      const spin = wheel.clone();
      const holder = new THREE.Group();
      holder.rotation.y = index % 2 === 0 ? 0 : Math.PI;
      holder.add(spin);
      const still = hub.clone();
      still.scale.z = index % 2 === 0 ? 1 : -1;
      steer.add(holder, still);
      for (const [name, list] of [['blade', car.blades], ['rim_blur', car.blurs]] as const) {
        const found = spin.getObjectByName(name);
        if (!found) throw new Error(`${file}'s wheel has no ${name}`);
        list.push(found);
      }
      car.solid.add(steer);
      car.wheels.push({ steer, spin, index });
    }
    return car;
  }

  update(vehicle: Vehicle, braking: boolean): void {
    const { spec } = this;
    this.root.position.set(vehicle.x, vehicle.z, -vehicle.y);
    this.root.rotation.y = vehicle.heading;
    this.body.rotation.set(vehicle.roll, 0, vehicle.pitch);
    this.road.value = vehicle.z;
    const [c, n] = [Math.cos(vehicle.heading), Math.sin(vehicle.heading)];
    this.ahead.value.set(c, 0, -n);
    this.sunwards.value.set(this.sun.x * c - this.sun.z * n, this.sun.x * n + this.sun.z * c).normalize();
    vehicle.wheels.forEach((w, i) => (this.resting[i]! += ((w.load > 0 ? 1 : 0) - this.resting[i]!) * 0.35));
    this.gaze.value += (Math.max(-0.5, Math.min(vehicle.steerAngle * 1.2, 0.5)) - this.gaze.value) * 0.06;
    this.light(vehicle, braking);
    this.shade.settle(this.ground, vehicle);
    if (this.spill.mesh.visible) this.spill.settle(this.ground, vehicle);
    this.smear.value = Math.min(vehicle.speed / spec.wheelRadius / 60, 2 * Math.PI);
    const smearing = this.smear.value > SMEAR_FROM;
    for (const blade of this.blades) blade.visible = !smearing;
    for (const blur of this.blurs) blur.visible = smearing;
    for (const { steer, spin, index } of this.wheels) {
      const front = index < 2;
      const side = index % 2 === 0 ? 1 : -1;
      const wheel = vehicle.wheels[index]!;
      const along = front ? spec.cgToFront : spec.cgToFront - spec.wheelbase;
      const across = (side * spec.track) / 2;
      const contact = wheel.travel + along * vehicle.pitch + across * vehicle.roll;
      steer.position.set(along, contact + spec.wheelRadius - SINK, -across);
      steer.rotation.y = front ? vehicle.steerAngle : 0;
      spin.rotation.z = -side * wheel.spin;
    }
  }

  /** Lamps follow the driving: indicators for slow, tight turns, and hazard lights after a crash or an emergency stop. */
  private light(vehicle: Vehicle, braking: boolean): void {
    const { lamps, turning } = this;
    const now = performance.now() / 1000;
    const ease = (lamp: Glow, target: number, rate: number) => (lamp.value += (target - lamp.value) * rate);
    ease(lamps.brake, braking ? 1 : 0, 0.4);
    lamps.tail.value = TAIL_LEVEL + (BRAKE_LEVEL - TAIL_LEVEL) * lamps.brake.value;
    ease(lamps.reverse, vehicle.reversing ? 1 : 0, 0.4);
    this.spill.mesh.visible = lamps.brake.value > 0.02 || lamps.reverse.value > 0.02;

    const crashed = Math.abs(vehicle.speed - this.lastSpeed) > 3;
    this.lastSpeed = vehicle.speed;
    if (crashed || (braking && vehicle.accel < -8 && vehicle.speed > 15)) this.hazardsUntil = now + HAZARD_TIME;
    const side = vehicle.speed > 0.8 && vehicle.speed < 11 && !vehicle.reversing && Math.abs(vehicle.steerAngle) > 0.13 ? Math.sign(vehicle.steerAngle) : 0;
    if (side !== 0 && side !== turning.side) Object.assign(turning, { side, since: now });
    else if (side !== 0) turning.since = Math.max(turning.since, now - 0.6);
    else if (now - turning.since > 1.2) turning.side = 0;
    const lit = (now * FLASHES_PER_SECOND) % 1 < 0.5;
    const hazards = now < this.hazardsUntil;
    ease(lamps.left, lit && (hazards || turning.side > 0) ? 1 : 0, 0.45);
    ease(lamps.right, lit && (hazards || turning.side < 0) ? 1 : 0, 0.45);
  }
}
