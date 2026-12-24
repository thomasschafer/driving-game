import * as THREE from 'three/webgpu';
import { mx_noise_float, pmremTexture, positionGeometry, step, vec3 } from 'three/tsl';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';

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

/** Cars parked along the street, many copies of a few types. */
export async function loadParked(assets: Assets, surroundings: THREE.Texture): Promise<THREE.Group> {
  const [{ scene }, cars] = await Promise.all([assets.model('parked.glb'), assets.json<ParkedCar[]>('parked.json')]);
  const library = materials(surroundings);
  const group = new THREE.Group();
  scene.updateMatrixWorld(true);
  for (const type of new Set(cars.map((c) => c.type))) {
    const model = scene.getObjectByName(type);
    if (!model) throw new Error(`parked.glb has no "${type}"`);
    const mine = cars.filter((c) => c.type === type);
    const places = mine.map((c) => new THREE.Matrix4().compose(
      new THREE.Vector3(c.x, c.z, -c.y),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, c.heading, c.pitch, 'YXZ')),
      new THREE.Vector3(1, 1, 1),
    ));
    model.traverse((o: THREE.Object3D) => {
      if (!(o instanceof THREE.Mesh)) return;
      const name = (o.material as THREE.Material).name;
      const material = library[name];
      if (!material) throw new Error(`No parked car material called "${name}"`);
      const mesh = new THREE.InstancedMesh(dequantised(o.geometry as THREE.BufferGeometry, o.matrixWorld), material, mine.length);
      mine.forEach((car, i) => {
        mesh.setMatrixAt(i, places[i]!);
        if (name === 'paint') mesh.setColorAt(i, new THREE.Color(...car.colour));
      });
      mesh.castShadow = name === 'paint' || name === 'gloss' || name === 'tyre';
      mesh.receiveShadow = true;
      mesh.computeBoundingSphere();
      group.add(mesh);
    });
  }
  return group;
}
