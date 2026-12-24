import * as THREE from 'three/webgpu';
import { attribute, mix, mx_noise_float, pmremTexture, positionGeometry, step, vec3 } from 'three/tsl';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import { DETAIL_LAYER } from '../render/layers';

interface ParkedCar {
  readonly type: string;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
  readonly pitch: number;
  readonly colour: readonly [number, number, number];
}

function materials(surroundings: THREE.Texture): Record<string, THREE.Material> {
  const reflections = pmremTexture(surroundings);
  const make = (options: THREE.MeshPhysicalNodeMaterialParameters) => {
    const m = new THREE.MeshPhysicalNodeMaterial(options);
    m.envNode = reflections;
    return m;
  };
  const plain = (colour: number, roughness: number, metalness = 0) => make({ color: colour, roughness, metalness });
  // Seven dark blocks with bites out of them pass for a registration at street distance.
  const plate = (colour: [number, number, number]) => {
    const m = plain(0xffffff, 0.45);
    const across = positionGeometry.z.add(0.26).div(0.52).mul(7.4);
    const letter = step(0.2, across.fract()).mul(step(across.fract(), 0.88)).mul(step(0.3, across)).mul(step(across, 7.1));
    const bites = step(-0.15, mx_noise_float(positionGeometry.mul(vec3(0, 42, 42)).add(across.floor())));
    m.colorNode = vec3(...colour).mul(letter.mul(bites).mul(0.92).oneMinus());
    return m;
  };
  return {
    paint: make({ color: 0xffffff, metalness: 0.25, roughness: 0.4, clearcoat: 1, clearcoatRoughness: 0.04 }),
    gloss: make({ color: 0x050506, roughness: 0.1 }), glass: make({ color: 0x050607, roughness: 0.03, transparent: true, opacity: 0.72 }),
    trim: plain(0x111112, 0.7), gap: plain(0x030303, 0.95), lining: plain(0x141415, 0.95), tyre: plain(0x141414, 0.85), alloy: plain(0xa8aaad, 0.32, 1),
    head_lamp: make({ color: 0x9aa0a4, roughness: 0.12, metalness: 0.7, clearcoat: 1 }), tail_lamp: make({ color: 0x4a0305, roughness: 0.15, clearcoat: 1 }),
    plate_rear: plate([0.78, 0.5, 0.02]), plate_front: plate([0.75, 0.75, 0.72]),
  };
}

/** Metres within which parked cars get their detailed model. */
const DETAILED_TO = 38;
/** And beyond which they aren't drawn at all. */
const GONE_AT = 260;

export interface Parked {
  readonly root: THREE.Group;
  update(camera: THREE.Vector3): void;
}

/** Cars parked along the street. */
export async function loadParked(assets: Assets, quality: Quality, surroundings: THREE.Texture): Promise<Parked> {
  const [{ scene }, cars] = await Promise.all([assets.model('parked.glb'), assets.json<ParkedCar[]>('parked.json')]);
  const library = materials(surroundings);
  scene.updateMatrixWorld(true);
  const paints = new Map<string, THREE.Material>();
  const model = (name: string) => {
    const node = scene.getObjectByName(name);
    if (!node) throw new Error(`parked.glb has no "${name}"`);
    const parts: { geometry: THREE.BufferGeometry; name: string }[] = [];
    node.traverse((o: THREE.Object3D) => {
      if (o instanceof THREE.Mesh) parts.push({ geometry: dequantised(o.geometry as THREE.BufferGeometry, o.matrixWorld), name: (o.material as THREE.Material).name });
    });
    return parts;
  };
  const types = [...new Set(cars.map((c) => c.type))];
  const models = new Map(types.map((type) => [type, model(type)]));
  const paint = (colour: ParkedCar['colour']): THREE.Material => {
    const key = colour.join();
    let found = paints.get(key);
    if (!found) {
      found = (library.paint as THREE.MeshPhysicalNodeMaterial).clone();
      (found as THREE.MeshPhysicalNodeMaterial).color.setRGB(...colour);
      (found as THREE.MeshPhysicalNodeMaterial).envNode = (library.paint as THREE.MeshPhysicalNodeMaterial).envNode;
      paints.set(key, found);
    }
    return found;
  };

  const root = new THREE.Group();
  const placed = cars.map((car) => {
    const build = (parts: { geometry: THREE.BufferGeometry; name: string }[]) => {
      const group = new THREE.Group();
      group.position.set(car.x, car.z, -car.y);
      group.rotation.set(0, car.heading, car.pitch, 'YXZ');
      for (const { geometry, name } of parts) {
        const mesh = new THREE.Mesh(geometry, name === 'paint' ? paint(car.colour) : library[name]);
        if (!mesh.material) throw new Error(`No parked car material called "${name}"`);
        mesh.castShadow = name === 'paint' || name === 'tyre';
        mesh.receiveShadow = true;
        if (name !== 'paint' && name !== 'glass') mesh.layers.set(DETAIL_LAYER);
        group.add(mesh);
      }
      root.add(group);
      return group;
    };
    return build(models.get(car.type)!);
  });

  // From further off each type is one draw, moved out of the way wherever the detailed car is showing.
  const reflections = pmremTexture(surroundings);
  const distant = new THREE.MeshStandardNodeMaterial({ metalness: 0.1, roughness: 0.3 });
  distant.envNode = reflections;
  const look = attribute<'vec4'>('color', 'vec4');
  const crowds = types.map((type) => {
    const node = model(`${type}_far`)[0];
    if (!node) throw new Error(`parked.glb has no ${type}_far`);
    const mine = cars.flatMap((car, i) => (car.type === type ? [i] : []));
    const geometry = node.geometry.clone();
    const material = distant.clone();
    material.envNode = reflections;
    const colours = new THREE.InstancedBufferAttribute(new Float32Array(mine.flatMap((i) => [...cars[i]!.colour])), 3);
    geometry.setAttribute('own', colours);
    material.colorNode = mix(look.rgb, attribute<'vec3'>('own', 'vec3'), look.a);
    const mesh = new THREE.InstancedMesh(geometry, material, mine.length);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    root.add(mesh);
    return { mesh, mine };
  });
  return {
    root,
    update(camera) {
      const close = placed.map((car) => (car.visible = car.position.distanceTo(camera) < DETAILED_TO * quality.detailRange));
      for (const { mesh, mine } of crowds) {
        let count = 0;
        for (const i of mine) {
          const group = placed[i]!;
          if (close[i] || group.position.distanceTo(camera) > GONE_AT) continue;
          group.updateMatrix();
          mesh.setMatrixAt(count, group.matrix);
          const { colour } = cars[i]!;
          mesh.geometry.getAttribute('own').setXYZ(count++, ...colour);
        }
        mesh.count = count;
        mesh.instanceMatrix.needsUpdate = true;
        mesh.geometry.getAttribute('own').needsUpdate = true;
      }
    },
  };
}
