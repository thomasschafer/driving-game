import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { attribute, float, mix, mx_noise_float, normalView, positionGeometry, positionViewDirection, pmremTexture, step, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import { DETAIL_LAYER } from '../render/layers';

export interface ParkedCar {
  readonly type: string;
  /** Which wheels it has. */
  readonly wheel: string;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
  readonly pitch: number;
  readonly roll: number;
  readonly colour: readonly [number, number, number];
  /** Whether the paint has metal flakes in it. */
  readonly metallic: boolean;
  /** 0 is just washed and 1 hasn't been for months. */
  readonly dirt: number;
  /** Place in the sheet of number plates. */
  readonly plate: number;
}

/** What parked.glb records about each type, in metres. x runs forward from the middle of the car. */
interface Size {
  readonly radius: number;
  readonly rear: number;
  readonly base: number;
  readonly hub: number;
}

/** The layout of parked.png. */
const PLATE_COLUMNS = 4;
const PLATE_ROWS = 40;

/** Drawn in this order, by the names that parked.glb gives them. */
type Surface = 'paint' | 'solid' | 'cabin' | 'glass' | 'plate';

/** A number that each car sets for itself, so that all of them can share one material. */
function own(read: (car: ParkedCar) => number) {
  return uniform(0).onObjectUpdate(({ object }) => {
    const car = object?.userData.car as ParkedCar | undefined;
    return car && read(car);
  });
}

function materials(surroundings: THREE.Texture, plates: THREE.Texture): Record<Surface, THREE.Material> {
  const reflections = pmremTexture(surroundings);
  const at = positionGeometry;
  const dirt = own((car) => car.dirt);
  // Road film: thick on the sills and behind the wheels, thinning upwards, and a trace of dust everywhere.
  const patches = mx_noise_float(at.mul(vec3(2.1, 5, 2.1))).mul(0.5).add(mx_noise_float(at.mul(vec3(9, 14, 9))).mul(0.25)).add(0.6);
  const film = at.y.smoothstep(0.12, 0.85).oneMinus().pow(1.5).mul(patches).mul(0.85).add(patches.mul(0.09)).mul(dirt).clamp(0, 0.9);
  const mud = vec3(0.115, 0.098, 0.078);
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

  const all = { paint, solid, cabin, glass, plate };
  for (const m of [paint, solid, glass, plate]) m.envNode = reflections;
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

/** Metres within which parked cars get their detailed model. */
const DETAILED_TO = 38;
/** And within which their seats and dashboards are drawn. */
const CABIN_TO = 26;
/** And beyond which they aren't drawn at all. */
const GONE_AT = 260;

export interface Parked {
  readonly root: THREE.Group;
  update(camera: THREE.Vector3): void;
}

/** Cars parked along the street. */
export async function loadParked(assets: Assets, quality: Quality, surroundings: THREE.Texture): Promise<Parked> {
  const [{ scene }, cars, plates] = await Promise.all([assets.model('parked.glb'), assets.json<ParkedCar[]>('parked.json'), plateSheet(assets, quality)]);
  const library = materials(surroundings, plates);
  scene.updateMatrixWorld(true);
  const model = (name: string) => {
    const node = scene.getObjectByName(name);
    if (!node) throw new Error(`parked.glb has no "${name}"`);
    const parts = new Map<string, THREE.BufferGeometry>();
    node.traverse((o: THREE.Object3D) => {
      if (o instanceof THREE.Mesh) parts.set((o.material as THREE.Material).name, dequantised(o.geometry as THREE.BufferGeometry, o.matrixWorld));
    });
    return { parts, size: node.userData as Size };
  };

  /** One type with one design of wheels, which join the rest of its solid parts so that they aren't four more draws. */
  const assemble = (type: string, wheel: string): Map<string, THREE.BufferGeometry> => {
    const { parts, size } = model(type);
    const [body, round] = [parts.get('solid'), model(`wheel_${wheel}`).parts.get('solid')];
    if (!body || !round) throw new Error(`parked.glb has no solid parts for "${type}" on "${wheel}" wheels`);
    const { radius, rear, base, hub } = size;
    if (![radius, rear, base, hub].every(Number.isFinite)) throw new Error(`parked.glb doesn't say how big "${type}" is`);
    const wheels = [0, 1, 2, 3].map((i) => {
      const right = i % 2 === 1;
      // No two stop at the same angle.
      const turn = new THREE.Matrix4().makeRotationZ(i * 2.3 + type.length);
      const place = new THREE.Matrix4().makeRotationY(right ? Math.PI : 0).multiply(turn).scale(new THREE.Vector3(radius, radius, radius));
      return round.clone().applyMatrix4(place.setPosition(rear + (i < 2 ? 0 : base), radius, right ? hub : -hub));
    });
    const whole = mergeGeometries([body, ...wheels]);
    if (!whole) throw new Error(`Could not put wheels on "${type}"`);
    return new Map(parts).set('solid', whole);
  };

  const root = new THREE.Group();
  const models = new Map<string, Map<string, THREE.BufferGeometry>>();
  const placed = cars.map((car) => {
    const key = `${car.type} ${car.wheel}`;
    const parts = models.get(key) ?? assemble(car.type, car.wheel);
    models.set(key, parts);
    const group = new THREE.Group();
    group.position.set(car.x, car.z, -car.y);
    group.rotation.set(car.roll, car.heading, car.pitch, 'YXZ');
    let cabin: THREE.Object3D | undefined;
    for (const [name, geometry] of parts) {
      const material = library[name as Surface];
      if (!material) throw new Error(`No parked car material called "${name}"`);
      const mesh = new THREE.Mesh(geometry, material);
      mesh.userData.car = car;
      mesh.castShadow = name === 'paint' || name === 'solid';
      mesh.receiveShadow = true;
      if (name === 'cabin' || name === 'plate') mesh.layers.set(DETAIL_LAYER);
      if (name === 'cabin') cabin = mesh;
      group.add(mesh);
    }
    if (!cabin) throw new Error(`parked.glb has nothing inside "${car.type}"`);
    root.add(group);
    return { group, cabin };
  });

  // From further off each type is one draw, moved out of the way wherever the detailed car is showing.
  const reflections = pmremTexture(surroundings);
  const look = attribute<'vec4'>('color', 'vec4');
  const crowds = [...new Set(cars.map((c) => c.type))].map((type) => {
    const node = model(`${type}_far`).parts.get('far');
    if (!node) throw new Error(`parked.glb has no ${type}_far`);
    const mine = cars.flatMap((car, i) => (car.type === type ? [i] : []));
    const geometry = node.clone();
    geometry.setAttribute('own', new THREE.InstancedBufferAttribute(new Float32Array(mine.length * 3), 3));
    const material = new THREE.MeshStandardNodeMaterial({ metalness: 0.1, roughness: 0.28 });
    material.envNode = reflections;
    material.colorNode = mix(look.rgb.mul(look.rgb), attribute<'vec3'>('own', 'vec3'), look.a);
    const mesh = new THREE.InstancedMesh(geometry, material, mine.length);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    root.add(mesh);
    return { mesh, mine };
  });
  return {
    root,
    update(camera) {
      const away = placed.map(({ group }) => group.position.distanceTo(camera) / quality.detailRange);
      placed.forEach(({ group, cabin }, i) => {
        group.visible = away[i]! < DETAILED_TO;
        cabin.visible = away[i]! < CABIN_TO;
      });
      for (const { mesh, mine } of crowds) {
        let count = 0;
        const paints = mesh.geometry.getAttribute('own');
        for (const i of mine) {
          const { group } = placed[i]!;
          if (group.visible || group.position.distanceTo(camera) > GONE_AT) continue;
          group.updateMatrix();
          mesh.setMatrixAt(count, group.matrix);
          paints.setXYZ(count++, ...cars[i]!.colour);
        }
        mesh.count = count;
        mesh.instanceMatrix.needsUpdate = true;
        paints.needsUpdate = true;
      }
    },
  };
}
