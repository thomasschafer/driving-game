import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { attribute, float, mix, mx_noise_float, normalView, positionGeometry, positionViewDirection, pmremTexture, step, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import { DETAIL_LAYER } from '../render/layers';

/** How brightly each kind of lamp is lit, 0 to 1. */
export interface Lights {
  brake: number;
  left: number;
  right: number;
  /** Daytime running lights. */
  running: number;
}

/** What tells one ordinary car from another. */
export interface CarLook {
  readonly type: string;
  /** Which wheels it has. */
  readonly wheel: string;
  readonly colour: readonly [number, number, number];
  /** Whether the paint has metal flakes in it. */
  readonly metallic: boolean;
  /** 0 is just washed and 1 hasn't been for months. */
  readonly dirt: number;
  /** Place in the sheet of number plates. */
  readonly plate: number;
  /** Cars without any are parked, with everything off. */
  readonly lights?: Lights;
}

/** What parked.glb records about each type, in metres. x runs forward from the middle of the car. */
export interface CarSize {
  readonly length: number;
  readonly width: number;
  readonly height: number;
  /** The wheels: their radius, how far along the back axle is, how far apart the axles are, and how far out their middles are. */
  readonly radius: number;
  readonly rear: number;
  readonly base: number;
  readonly hub: number;
  /** How far along the driver's hips are, the height of the top of the seat, and optionally how far right of centre. */
  readonly seat: readonly [number, number] | readonly [number, number, number];
}

/** How many number plates there are in parked.png. */
export const PLATES = 160;

/** The layout of parked.png. */
const PLATE_COLUMNS = 4;
const PLATE_ROWS = 40;

/** Drawn in this order, by the names that parked.glb gives them. */
type Surface = 'paint' | 'solid' | 'cabin' | 'glass' | 'plate';

/** A number that each car sets for itself, so that all of them can share one material. */
function own(read: (car: CarLook) => number) {
  return uniform(0).onObjectUpdate(({ object }) => {
    const car = object?.userData.car as CarLook | undefined;
    if (!car) throw new Error('A car was drawn without saying how it looks');
    return read(car);
  });
}

/** How the parts that light up are marked, in the alpha of parked.glb's colours. tools/car/traffic.py has the same list. */
const LAMPS = { brake: 0.85, running: 0.7, indicator: 0.55, display: 0.4 };

type Level = THREE.Node<'float'>;

/** The light from a car's lamps, given how it's marked, which side it's on (left is negative) and how brightly each is lit. */
function glow(mark: Level, side: Level, lit: { readonly [lamp in keyof Lights]: Level }) {
  const is = (lamp: number) => step(mark.sub(lamp).abs(), 0.06);
  const blinking = side.lessThan(0).select(lit.left, lit.right);
  const amber = vec3(1, 0.26, 0.004).mul(2.8);
  // Running lights turn amber while that side is indicating.
  const front = mix(vec3(1, 0.98, 0.94).mul(lit.running.mul(3)), amber, blinking);
  const display = vec3(1, 0.45, 0.02).mul(lit.running.mul(1.9));
  return vec3(1, 0.006, 0.004).mul(lit.brake.mul(2.6)).mul(is(LAMPS.brake)).add(front.mul(is(LAMPS.running))).add(amber.mul(blinking).mul(is(LAMPS.indicator))).add(display.mul(is(LAMPS.display)));
}

function materials(surroundings: THREE.Texture, plates: THREE.Texture): Record<Surface | 'wheel', THREE.Material> {
  const reflections = pmremTexture(surroundings);
  const at = positionGeometry;
  const dirt = own((car) => car.dirt);
  // Road film: thick on the sills and behind the wheels, thinning upwards, and a trace of dust everywhere.
  const patches = mx_noise_float(at.mul(vec3(2.1, 5, 2.1))).mul(0.5).add(mx_noise_float(at.mul(vec3(9, 14, 9))).mul(0.25)).add(0.6);
  const film = at.y.smoothstep(0.12, 0.85).oneMinus().pow(1.5).mul(patches).mul(0.62).add(patches.mul(0.06)).mul(dirt).clamp(0, 0.9);
  const mud = vec3(0.105, 0.095, 0.082);
  const facing = normalView.dot(positionViewDirection).abs();
  const glancing = facing.oneMinus().pow(5);

  const paint = new THREE.MeshPhysicalNodeMaterial({ clearcoat: 1 });
  const metallic = own((car) => (car.metallic ? 1 : 0));
  const flake = mx_noise_float(at.mul(600)).mul(0.16).mul(metallic).add(1);
  const base = vec3(own((car) => car.colour[0]), own((car) => car.colour[1]), own((car) => car.colour[2]));
  paint.colorNode = mix(base.mul(mix(float(1), facing.pow(1.5).mul(0.75).add(0.42), metallic)).mul(flake), mud, film);
  paint.metalnessNode = metallic.mul(0.5).mul(film.oneMinus());
  paint.roughnessNode = mix(mix(float(0.5), float(0.36), metallic), float(0.9), film);
  paint.clearcoatNode = film.mul(1.15).oneMinus().max(0);
  paint.clearcoatRoughnessNode = dirt.mul(0.10).add(0.03);

  const tint = attribute<'vec4'>('color', 'vec4');
  const surface = uv();
  const solid = new THREE.MeshStandardNodeMaterial();
  solid.colorNode = mix(tint.rgb.mul(tint.rgb), mud, film.mul(0.8));
  solid.roughnessNode = mix(surface.x, float(0.92), film);
  solid.metalnessNode = surface.y.mul(film.oneMinus());
  const lit = (lamp: keyof Lights) => own((car) => car.lights?.[lamp] ?? 0);
  solid.emissiveNode = glow(tint.a, at.z, { brake: lit('brake'), left: lit('left'), right: lit('right'), running: lit('running') });

  // Turning wheels are instances of one mesh, so they can't each have their own dirt.
  const wheel = new THREE.MeshStandardNodeMaterial();
  wheel.colorNode = mix(tint.rgb.mul(tint.rgb), mud, 0.22);
  wheel.roughnessNode = surface.x.mul(0.8).add(0.18);
  wheel.metalnessNode = surface.y.mul(0.8);

  // The roof hides most of the sky from the inside.
  const cabin = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  cabin.colorNode = tint.rgb.mul(tint.rgb);
  cabin.roughnessNode = surface.x;
  cabin.aoNode = at.y.smoothstep(0.35, 1.25).mul(0.4).add(0.2);

  const glass = new THREE.MeshStandardNodeMaterial({ metalness: 0, roughness: 0.03, transparent: true });
  const dust = dirt.mul(0.10).mul(patches);
  glass.colorNode = mix(tint.rgb.mul(tint.rgb), mud, dust.mul(1.5));
  glass.opacityNode = mix(tint.a.add(dust).min(1), float(1), glancing);

  const plate = new THREE.MeshStandardNodeMaterial({ metalness: 0, roughness: 0.35 });
  const number = own((car) => car.plate);
  const back = step(0.5, surface.x);
  const cell = vec2(number.mod(PLATE_COLUMNS), number.div(PLATE_COLUMNS).floor());
  const local = vec2(surface.x.mul(2).sub(back), surface.y.oneMinus());
  const ink = texture(plates, cell.add(local).div(vec2(PLATE_COLUMNS, PLATE_ROWS))).r;
  plate.colorNode = mix(mix(mix(vec3(0.68, 0.68, 0.65), vec3(0.76, 0.50, 0.015), back), vec3(0.008), ink), mud, film.mul(0.7));

  const all = { paint, solid, wheel, cabin, glass, plate };
  for (const m of [paint, solid, wheel, glass, plate]) m.envNode = reflections;
  // Windows and arches are open from behind, where the sun can get in.
  for (const m of Object.values(all)) m.shadowSide = THREE.DoubleSide;
  return all;
}

async function plateSheet(assets: Assets, quality: Quality): Promise<THREE.Texture> {
  const image = await createImageBitmap(new Blob([await assets.bytes('parked.png')], { type: 'image/png' }), { colorSpaceConversion: 'none' });
  const map = new THREE.Texture(image);
  map.flipY = false;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.anisotropy = quality.anisotropy;
  map.needsUpdate = true;
  return map;
}

/** Parts too small to matter in reflections and shadows. */
const DETAILS: readonly string[] = ['cabin', 'plate'] satisfies Surface[];
const CASTS_SHADOW: readonly string[] = ['paint', 'solid'] satisfies Surface[];

/** The ordinary cars of the town, parked or moving. */
export class CarModels {
  readonly crowds: Crowds;
  private readonly whole = new Map<string, Map<string, THREE.BufferGeometry>>();
  private readonly pieces = new Map<string, { readonly parts: ReadonlyMap<string, THREE.BufferGeometry>; readonly data: Partial<CarSize> }>();

  private constructor(scene: THREE.Object3D, private readonly library: ReturnType<typeof materials>, surroundings: THREE.Texture) {
    scene.updateMatrixWorld(true);
    // Each piece is a node with one mesh for each material.
    for (const node of scene.children) {
      const parts = new Map<string, THREE.BufferGeometry>();
      node.traverse((o) => {
        if (o instanceof THREE.Mesh) parts.set((o.material as THREE.Material).name, dequantised(o.geometry as THREE.BufferGeometry, o.matrixWorld));
      });
      this.pieces.set(node.name, { parts, data: node.userData as Partial<CarSize> });
    }
    this.crowds = new Crowds((type) => this.part(`${type}_far`, 'far'), surroundings);
  }

  static async load(assets: Assets, quality: Quality, surroundings: THREE.Texture): Promise<CarModels> {
    const [{ scene }, plates] = await Promise.all([assets.model('parked.glb'), plateSheet(assets, quality)]);
    return new CarModels(scene, materials(surroundings, plates), surroundings);
  }

  size(type: string): CarSize {
    const { length, width, height, radius, rear, base, hub, seat } = this.piece(type).data;
    for (const value of [length, width, height, radius, rear, base, hub, ...(seat ?? [undefined])]) {
      if (!Number.isFinite(value)) throw new Error(`parked.glb doesn't say how big "${type}" is`);
    }
    return { length, width, height, radius, rear, base, hub, seat } as CarSize;
  }

  /** A detailed car, with its wheels fixed to it or left off. */
  car(look: CarLook, wheels: boolean): THREE.Group {
    const group = new THREE.Group();
    for (const [name, geometry] of wheels ? this.standing(look.type, look.wheel) : this.piece(look.type).parts) {
      const material = this.library[name as Surface];
      if (!material) throw new Error(`No car material called "${name}"`);
      const mesh = new THREE.Mesh(geometry, material);
      mesh.userData.car = look;
      mesh.castShadow = CASTS_SHADOW.includes(name);
      mesh.receiveShadow = true;
      if (DETAILS.includes(name)) mesh.layers.set(DETAIL_LAYER);
      group.add(mesh);
    }
    return group;
  }

  /** Instances of one design of wheel, with a radius of 1, facing left (-z). */
  wheels(design: string, count: number): THREE.InstancedMesh {
    const mesh = new THREE.InstancedMesh(this.part(`wheel_${design}`, 'solid'), this.library.wheel, count);
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    return mesh;
  }

  /** One type with one design of wheels, which join the rest of its solid parts so that they aren't four more draws. */
  private standing(type: string, wheel: string): Map<string, THREE.BufferGeometry> {
    const key = `${type} ${wheel}`;
    const known = this.whole.get(key);
    if (known) return known;
    const round = this.part(`wheel_${wheel}`, 'solid');
    const wheels = [0, 1, 2, 3].map((i) => round.clone().applyMatrix4(wheelPlace(this.size(type), i, 0, i * 2.3 + type.length, new THREE.Matrix4())));
    const solid = mergeGeometries([this.part(type, 'solid'), ...wheels]);
    if (!solid) throw new Error(`Could not put wheels on "${type}"`);
    const parts = new Map(this.piece(type).parts).set('solid', solid);
    this.whole.set(key, parts);
    return parts;
  }

  private piece(name: string) {
    const found = this.pieces.get(name);
    if (!found) throw new Error(`parked.glb has no "${name}"`);
    return found;
  }

  private part(name: string, material: string): THREE.BufferGeometry {
    const found = this.piece(name).parts.get(material);
    if (!found) throw new Error(`parked.glb has no ${material} part for "${name}"`);
    return found;
  }
}

const scale = new THREE.Vector3();
const turned = new THREE.Matrix4();

/** Where a wheel goes on a car: back left, back right, front left, front right. `spin` is how far it has rolled, in radians. */
export function wheelPlace({ radius, rear, base, hub }: CarSize, index: number, steer: number, spin: number, out: THREE.Matrix4): THREE.Matrix4 {
  const right = index % 2 === 1;
  // The model faces left, so on the right it's turned round and rolls the other way.
  out.makeRotationY((right ? Math.PI : 0) + (index < 2 ? 0 : steer)).multiply(turned.makeRotationZ(right ? spin : -spin)).scale(scale.setScalar(radius));
  return out.setPosition(rear + (index < 2 ? 0 : base), radius, right ? hub : -hub);
}

/** The most distant cars of one type. A whole estate's can be in reach at the highest settings. */
const CROWD = 512;
const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0);

/**
 * Cars further off: one draw for each type. Each car keeps its place among the instances for as long as it's shown, because
 * that's how its movement since the last frame is worked out.
 */
export class Crowds {
  readonly root = new THREE.Group();
  private readonly types = new Map<string, { readonly mesh: THREE.InstancedMesh; readonly slots: (CarLook | undefined)[]; readonly colours: THREE.InstancedBufferAttribute; readonly lights: THREE.InstancedBufferAttribute }>();
  private readonly material: THREE.Material;

  constructor(private readonly shape: (type: string) => THREE.BufferGeometry, surroundings: THREE.Texture) {
    const look = attribute<'vec4'>('color', 'vec4');
    const lights = attribute<'vec4'>('lights', 'vec4');
    const material = new THREE.MeshStandardNodeMaterial({ metalness: 0.1, roughness: 0.28 });
    material.envNode = pmremTexture(surroundings);
    material.colorNode = mix(look.rgb.mul(look.rgb), attribute<'vec3'>('own', 'vec3'), step(0.95, look.a));
    material.emissiveNode = glow(look.a, positionGeometry.z, { brake: lights.x.mul(0.6), left: lights.y.mul(0.5), right: lights.z.mul(0.5), running: lights.w.mul(0.35) });
    this.material = material;
  }

  show(look: CarLook, matrix: THREE.Matrix4): void {
    const { mesh, slots, colours, lights } = this.crowd(look.type);
    let slot = slots.indexOf(look);
    if (slot < 0) {
      slot = slots.indexOf(undefined);
      if (slot < 0) slot = slots.length;
      if (slot >= CROWD) throw new Error(`More than ${CROWD} cars of type "${look.type}"`);
      slots[slot] = look;
      mesh.count = slots.length;
      mesh.visible = true;
      colours.setXYZ(slot, ...look.colour);
      colours.needsUpdate = true;
    }
    if (look.lights) {
      const { brake, left, right, running } = look.lights;
      lights.setXYZW(slot, brake, left, right, running);
      lights.needsUpdate = true;
    } else if (lights.getX(slot) + lights.getY(slot) + lights.getZ(slot) + lights.getW(slot) > 0) {
      lights.setXYZW(slot, 0, 0, 0, 0);
      lights.needsUpdate = true;
    }
    mesh.setMatrixAt(slot, matrix);
    mesh.instanceMatrix.needsUpdate = true;
  }

  hide(look: CarLook): void {
    const crowd = this.types.get(look.type);
    const slot = crowd?.slots.indexOf(look) ?? -1;
    if (!crowd || slot < 0) return;
    const { mesh, slots } = crowd;
    slots[slot] = undefined;
    while (slots.length && !slots.at(-1)) slots.pop();
    mesh.setMatrixAt(slot, HIDDEN);
    mesh.instanceMatrix.needsUpdate = true;
    mesh.count = slots.length;
    mesh.visible = slots.length > 0;
  }

  private crowd(type: string) {
    const known = this.types.get(type);
    if (known) return known;
    const geometry = this.shape(type).clone();
    const colours = new THREE.InstancedBufferAttribute(new Float32Array(CROWD * 3), 3);
    const lights = new THREE.InstancedBufferAttribute(new Float32Array(CROWD * 4), 4);
    geometry.setAttribute('own', colours);
    geometry.setAttribute('lights', lights);
    const mesh = new THREE.InstancedMesh(geometry, this.material, CROWD);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.count = 0;
    this.root.add(mesh);
    const made = { mesh, slots: [], colours, lights };
    this.types.set(type, made);
    return made;
  }
}
