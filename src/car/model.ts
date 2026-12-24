import * as THREE from 'three/webgpu';
import { float, mix, mx_noise_float, normalView, positionGeometry, positionViewDirection, pmremTexture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';
import { DETAIL_LAYER } from '../render/layers';
import type { CarSpec } from './spec';
import type { Vehicle } from './vehicle';

const CASTS_SHADOW = new Set(['paint', 'gloss', 'satin', 'tyre', 'rim_black']);

/** Lamp brightness when just lit, and when braking. */
const TAIL_LEVEL = 0.2;
const BRAKE_LEVEL = 1.5;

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
  m.colorNode = mix(vec3(0.0085), vec3(0.0012), sipe.mul(crown)).add(vec3(0.006).mul(letters.mul(crown.oneMinus()))).add(crown.mul(0.004));
  return m;
}

type Glow = ReturnType<typeof uniform<'float', number>>;

function materials(environment: THREE.Texture, brake: Glow): Record<string, THREE.Material> {
  const reflections = pmremTexture(environment);
  const make = (options: THREE.MeshPhysicalNodeMaterialParameters) => {
    const m = new THREE.MeshPhysicalNodeMaterial(options);
    m.envNode = reflections;
    return m;
  };
  const plain = (colour: number, rough: number, metal = 0) => make({ color: colour, roughness: rough, metalness: metal });

  const paint = make({ metalness: 0.55, roughness: 0.36, clearcoat: 1, clearcoatRoughness: 0.025 });
  const facing = normalView.dot(positionViewDirection).abs();
  // Metallic flake: brighter face-on, deeper at the edges, with a fine sparkle.
  const flake = mx_noise_float(positionGeometry.mul(700)).mul(0.14).add(1);
  paint.colorNode = mix(vec3(0.007, 0.014, 0.034), vec3(0.027, 0.052, 0.112), facing.pow(1.6)).mul(flake);

  const gloss = make({ color: 0x050506, roughness: 0.07, clearcoat: 1, clearcoatRoughness: 0.02 });
  const glass = (opacity: number) => make({ color: 0x07090a, roughness: 0.03, metalness: 0, transparent: true, opacity, specularIntensity: 1, ior: 1.52 });
  const lamp = (r: number, g: number, b: number, glow: THREE.Node<'float'> | number) => {
    const m = make({ color: new THREE.Color(r * 0.5, g * 0.5, b * 0.5), roughness: 0.25, clearcoat: 1 });
    m.emissiveNode = vec3(r, g, b).mul(typeof glow === 'number' ? float(glow) : glow);
    return m;
  };
  const rubber = make({ color: 0x0b0b0c, roughness: 0.78, specularIntensity: 0.45 });
  return {
    paint, gloss, glass: glass(0.45), glass_dark: glass(0.78),
    chrome: plain(0xd4d6da, 0.13, 1), trim: rubber, wiper: rubber, gap: plain(0x020202, 0.95), mirror: plain(0xffffff, 0.02, 1),
    lining: plain(0x1a1a1b, 0.95), cloth: plain(0x8d8f8c, 0.8), lamp_dark: make({ color: 0x0b0809, roughness: 0.1, clearcoat: 1 }),
    satin: plain(0x0c0c0d, 0.34), brake_glow: lamp(1, 0, 0, brake.sub(TAIL_LEVEL)),
    tail_glow: lamp(1, 0, 0, brake), head_glow: lamp(1, 0.97, 0.92, 2.6), reflector: make({ color: 0x5c0406, roughness: 0.15, clearcoat: 1 }),
    plate_rear: plain(0xe3b51a, 0.4), plate_front: plain(0xe8e8e4, 0.4), plate_text: plain(0x050505, 0.5),
    tyre: tread(plain(0x171717, 0.82)), rim_black: make({ color: 0x08080a, roughness: 0.2, clearcoat: 1 }), rim_bright: plain(0xc3c6ca, 0.25, 1), disc: plain(0x77787a, 0.4, 1),
  };
}

/** The visible car, posed from the physics each frame. */
export class CarModel {
  readonly root = new THREE.Group();
  private readonly body = new THREE.Group();
  private readonly wheels: { steer: THREE.Group; spin: THREE.Object3D; index: number }[] = [];
  private readonly shade: THREE.Mesh;
  private readonly brake = uniform(TAIL_LEVEL);

  private constructor(private readonly spec: CarSpec) {
    this.shade = CarModel.underside(spec);
    this.root.add(this.body, this.shade);
    this.shade.layers.set(DETAIL_LAYER);
  }

  /** The sky is hidden from the road under the car, which the live shadows (sunlight only) don't show. */
  private static underside(spec: CarSpec): THREE.Mesh {
    const reach = 0.9;
    const [length, width] = [spec.length + reach * 2, spec.width + reach * 2];
    const material = new THREE.MeshBasicNodeMaterial({ color: 0x000000, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 });
    const at = uv().sub(0.5).abs().mul(vec2(length, width));
    const outside = at.sub(vec2(spec.length / 2 - 0.35, spec.width / 2 - 0.3)).max(0).length();
    material.opacityNode = outside.div(reach + 0.3).oneMinus().max(0).pow(2.2).mul(0.86);
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(length, width).rotateX(-Math.PI / 2), material);
    mesh.position.set(spec.cgToFront - spec.wheelbase / 2 - 0.1, 0.02, 0);
    return mesh;
  }

  static async load(assets: Assets, file: string, spec: CarSpec, environment: THREE.Texture): Promise<CarModel> {
    const { scene } = await assets.model(file);
    scene.updateMatrixWorld(true);
    const car = new CarModel(spec);
    const library = materials(environment, car.brake);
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
        material.shadowSide = THREE.DoubleSide;
        mesh.castShadow = CASTS_SHADOW.has(surface);
        mesh.receiveShadow = true;
        group.add(mesh);
      });
      return group;
    };
    const body = part('body');
    const wheel = part('wheel');
    // The model's origin is mid-wheelbase; the physics works from the centre of mass.
    body.position.x = spec.cgToFront - spec.wheelbase / 2;
    car.body.add(body);
    for (let index = 0; index < 4; index++) {
      const steer = new THREE.Group();
      const spin = wheel.clone();
      const holder = new THREE.Group();
      holder.rotation.y = index % 2 === 0 ? 0 : Math.PI;
      holder.add(spin);
      steer.add(holder);
      car.root.add(steer);
      car.wheels.push({ steer, spin, index });
    }
    return car;
  }

  update(vehicle: Vehicle, braking: boolean): void {
    const { spec } = this;
    this.root.position.set(vehicle.x, vehicle.z, -vehicle.y);
    this.root.rotation.y = vehicle.heading;
    this.body.rotation.set(-vehicle.roll, 0, vehicle.pitch);
    // Lie flat on whatever the wheels are standing on.
    const [fl, fr, rl, rr] = vehicle.wheels.map((w, i) => w.travel + (i < 2 ? spec.cgToFront : spec.cgToFront - spec.wheelbase) * vehicle.pitch + ((i % 2 === 0 ? 1 : -1) * spec.track * vehicle.roll) / 2) as [number, number, number, number];
    this.shade.position.y = (fl + fr + rl + rr) / 4 + 0.02;
    this.shade.rotation.set(-(fl + rl - fr - rr) / 2 / spec.track, 0, (fl + fr - rl - rr) / 2 / spec.wheelbase);
    this.brake.value += ((braking ? BRAKE_LEVEL : TAIL_LEVEL) - this.brake.value) * 0.35;
    for (const { steer, spin, index } of this.wheels) {
      const front = index < 2;
      const side = index % 2 === 0 ? 1 : -1;
      const wheel = vehicle.wheels[index]!;
      const along = front ? spec.cgToFront : spec.cgToFront - spec.wheelbase;
      const across = (side * spec.track) / 2;
      const contact = wheel.travel + along * vehicle.pitch + across * vehicle.roll;
      steer.position.set(along, contact + spec.wheelRadius, -across);
      steer.rotation.y = front ? vehicle.steerAngle : 0;
      spin.rotation.z = -side * wheel.spin;
    }
  }
}
