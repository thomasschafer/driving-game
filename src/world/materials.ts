import * as THREE from 'three/webgpu';
import { attribute, Fn, fract, mix, mx_noise_float, positionWorld, step, texture, uv, vec2, vec3 } from 'three/tsl';
import { fetchOk } from './ground';

type Surfaces = Record<string, { source: string; size: [number, number] }>;

/**
 * Materials for the street model, by the names tools/world gives them. Vertex colours tint each building; the vertex alpha
 * carries a random number per window.
 */
export async function streetMaterials(base: string, renderer: THREE.WebGPURenderer): Promise<Record<string, THREE.Material>> {
  const surfaces = (await (await fetchOk(`${base}/textures/textures.json`)).json()) as Surfaces;
  const loader = new THREE.TextureLoader();
  const load = async (file: string, colour: boolean) => {
    const map = await loader.loadAsync(`${base}/textures/${file}.webp`);
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.colorSpace = colour ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    map.anisotropy = Math.min(8, renderer.getMaxAnisotropy());
    return map;
  };
  const tint = attribute<'vec4'>('color', 'vec4');

  /** A photographed surface at its real size, with slow brightness drift so repeats don't show. */
  const scanned = async (name: string, options: { bump?: number; rough?: number; drift?: number; gain?: number } = {}) => {
    const surface = surfaces[name];
    if (!surface) throw new Error(`No texture called "${name}"`);
    const [colour, normal, surfaceMap] = await Promise.all([load(`${name}_c`, true), load(`${name}_n`, false), load(`${name}_r`, false)]);
    const m = new THREE.MeshStandardNodeMaterial();
    const at = uv().div(vec2(...surface.size));
    const drift = mx_noise_float(positionWorld.mul(0.35)).mul(0.6).add(mx_noise_float(positionWorld.mul(1.7)).mul(0.4)).mul(options.drift ?? 0.14).add(options.gain ?? 1);
    m.colorNode = texture(colour, at).rgb.mul(tint.rgb).mul(drift);
    m.normalMap = normal;
    normal.repeat.set(1 / surface.size[0], 1 / surface.size[1]);
    m.normalScale.setScalar(options.bump ?? 1);
    const arm = texture(surfaceMap, at);
    m.roughnessNode = arm.g.mul(options.rough ?? 1).clamp(0.05, 1);
    m.aoNode = arm.r;
    m.metalness = 0;
    return m;
  };
  const plain = (roughness: number, metalness = 0) => {
    const m = new THREE.MeshStandardNodeMaterial({ roughness, metalness });
    m.colorNode = tint.rgb;
    return m;
  };

  // Upstairs windows: dark rooms, some with curtains or blinds, behind reflective and slightly wavy glass.
  const glass = new THREE.MeshPhysicalNodeMaterial({ roughness: 0.03, metalness: 0, ior: 1.52 });
  glass.colorNode = Fn(() => {
    const p = uv();
    const random = tint.a;
    const edge = p.x.sub(0.5).abs().mul(2);
    const curtain = step(fract(random.mul(7.3)).mul(0.5).add(0.45), edge).mul(step(0.35, fract(random.mul(3.7))));
    const blind = step(fract(random.mul(11.1)).mul(0.6).add(0.4), p.y).mul(step(0.7, fract(random.mul(5.9))));
    const folds = p.x.mul(60).sin().mul(0.12).add(0.88);
    const cloth = mix(vec3(0.42, 0.40, 0.36), vec3(0.30, 0.22, 0.17), fract(random.mul(17))).mul(folds);
    const depth = mix(vec3(0.010, 0.011, 0.013), vec3(0.035, 0.032, 0.028), p.y);
    return mix(depth, cloth.mul(0.55), curtain.max(blind));
  })();

  const shopglass = new THREE.MeshPhysicalNodeMaterial({ color: 0x0a0c0c, roughness: 0.02, transparent: true, opacity: 0.16, ior: 1.52, depthWrite: false });
  shopglass.specularIntensity = 1;

  const inside = new THREE.MeshStandardNodeMaterial({ roughness: 0.85 });
  inside.colorNode = tint.rgb;
  inside.emissiveNode = tint.rgb.mul(vec3(1, 0.88, 0.72)).mul(0.32);
  const lamp = new THREE.MeshBasicNodeMaterial();
  lamp.colorNode = tint.rgb.mul(5);

  const signs = await load('signs', true);
  signs.wrapS = signs.wrapT = THREE.ClampToEdgeWrapping;
  const sign = new THREE.MeshStandardNodeMaterial({ roughness: 0.45, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
  sign.colorNode = tint.rgb;
  sign.opacityNode = texture(signs, uv()).a;

  const lead = plain(0.6);
  lead.colorNode = vec3(0.20, 0.21, 0.22).mul(mx_noise_float(positionWorld.mul(2)).mul(0.2).add(1));
  const clay = plain(0.85);
  clay.colorNode = vec3(0.36, 0.13, 0.065).mul(tint.rgb).mul(mx_noise_float(positionWorld.mul(9)).mul(0.25).add(1));
  const wood = plain(0.75);
  wood.colorNode = tint.rgb.mul(mx_noise_float(positionWorld.mul(vec3(14, 14, 2))).mul(0.35).add(1));
  const metal = plain(0.35);
  const paint = plain(0.32);
  const joinery = plain(0.5);
  joinery.colorNode = tint.rgb.mul(mx_noise_float(positionWorld.mul(3)).mul(0.06).add(0.97));

  const names = ['brick_old', 'brick_red', 'brick_dark', 'stone', 'render', 'tiles', 'slate', 'setts', 'pavers', 'paving', 'asphalt', 'asphalt_old', 'grass', 'concrete'];
  const options: Record<string, Parameters<typeof scanned>[1]> = {
    asphalt: { drift: 0.22, gain: 0.62 }, asphalt_old: { drift: 0.2, gain: 1.1 }, setts: { drift: 0.2, gain: 1.35, bump: 1.2 }, pavers: { drift: 0.2 }, grass: { drift: 0.3, gain: 0.9 },
    render: { drift: 0.08, bump: 0.6 }, tiles: { drift: 0.25, gain: 0.9 },
  };
  const loaded = await Promise.all(names.map(async (n) => [n, await scanned(n, options[n])] as const));
  return { ...Object.fromEntries(loaded), glass, shopglass, inside, lamp, sign, lead, clay, wood, metal, paint, plain: joinery };
}
