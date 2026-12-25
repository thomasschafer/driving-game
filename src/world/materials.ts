import * as THREE from 'three/webgpu';
import { attribute, cameraPosition, cameraViewMatrix, Fn, fract, mix, mx_noise_float, normalMap, normalView, pmremTexture, positionViewDirection, positionWorld, specularColor, specularColorBlended, specularF90, step, texture, time, uniform, uv, vec2, vec3 } from 'three/tsl';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import { leafNormal } from '../render/geometry';
import { clearOfCamera } from './trees';

/** As in tools/world/bake.py. */
const BAKE_SCALE = 5;
const WEATHER_HEIGHT = 12;
/** Baked irradiance on open ground under the whole sky, to judge how enclosed a spot is. */
const OPEN_SKY = 1.5;

/** Reflections only: the diffuse half of the ambient light comes from the bake. */
class ReflectionNode extends THREE.EnvironmentNode {
  static get type(): string {
    return 'ReflectionNode';
  }

  setup(builder: THREE.NodeBuilder): undefined {
    const context = builder.context as { irradiance: THREE.Node };
    const { irradiance } = context;
    context.irradiance = vec3(0).toVar();
    super.setup(builder);
    context.irradiance = irradiance;
    return undefined;
  }
}

/** Layers of the masonry textures, as in tools/world/build_street.py. The first WALLS of them weather like walls. */
const MASONRY = ['brick_old', 'brick_red', 'brick_dark', 'stone', 'ashlar', 'render', 'tiles', 'slate', 'concrete', 'hedge'];
const WALLS = 6;

/** How deep brick and clay tile print, and their colour; tunable as `game.brick`. */
export const BRICK = { depth: uniform(1.15), tint: uniform(new THREE.Color(0.94, 1.05, 1.08)), bump: uniform(1.6) };

type Surfaces = Record<string, { source: string; size: [number, number] }>;

/**
 * Materials for the street model, by the names tools/world gives them. Vertex colours tint each building; the vertex alpha
 * carries a random number per window.
 */
export async function streetMaterials(assets: Assets, quality: Quality, surroundings: THREE.Texture): Promise<Record<string, THREE.Material>> {
  const surfaces = await assets.json<Surfaces>('textures/textures.json');
  const load = async (file: string, colour: boolean) => {
    const map = await assets.texture(`textures/${file}`, colour);
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.anisotropy = quality.anisotropy;
    return map;
  };
  const tint = attribute<'vec4'>('color', 'vec4');
  const light = attribute<'vec4'>('color_1', 'vec4');
  const above = light.a.mul(WEATHER_HEIGHT);
  const baked = light.rgb.pow(2).mul(BAKE_SCALE);
  const openness = baked.dot(vec3(0.2126, 0.7152, 0.0722)).div(OPEN_SKY).clamp(0.02, 1);
  const reflected = pmremTexture(surroundings);

  /**
   * How much a surface shines towards a low sun or sky, as a share of what a smooth one would. Rough ones are full of
   * their own shadows, and without this all of them would turn white against the sun.
   */
  const dull = <M extends THREE.MeshStandardNodeMaterial>(m: M, glare: number): M => {
    m.setupSpecular = () => {
      const straight = vec3(0.04 * Math.min(1, glare * 2));
      specularColor.assign(straight);
      specularColorBlended.assign(straight);
      specularF90.assign(glare);
    };
    return m;
  };

  /** Light a material from the bake, with reflections of the street around the player. */
  const lit = <M extends THREE.MeshStandardNodeMaterial>(m: M, enclosed = true): M => {
    m.lightMapNode = baked;
    m.setupEnvironment = () => new ReflectionNode(enclosed ? reflected.mul(openness) : reflected);
    return m;
  };

  /** Dirt splashed up from the pavement, rain streaks running down, and damp green patches low in the shade. */
  const weathered = Fn(([clean, streaky]: [THREE.Node<'vec3'>, THREE.Node<'float'>]) => {
    const patchy = mx_noise_float(positionWorld.mul(0.9)).mul(0.5).add(0.5);
    const splash = above.mul(-2.6).exp().mul(patchy.mul(0.6).add(0.4)).mul(0.55);
    const along = positionWorld.x.add(positionWorld.z);
    const streaks = mx_noise_float(vec3(along.mul(4.5), positionWorld.y.mul(0.28), 3)).smoothstep(0.12, 0.75).mul(streaky);
    const damp = baked.g.smoothstep(0.25, 0.9).oneMinus().mul(above.mul(-0.9).exp()).mul(mx_noise_float(positionWorld.mul(2.3)).smoothstep(-0.1, 0.6)).mul(0.4);
    const dirty = mix(clean, clean.mul(vec3(0.42, 0.38, 0.33)), splash.add(streaks).clamp(0, 0.75));
    return mix(dirty, clean.dot(vec3(0.33)).mul(vec3(0.42, 0.52, 0.26)), damp);
  });

  /** Grass isn't one green: lush and thin patches metres across, tufts, and dry ends where it's thinnest. */
  const lawn = Fn(([photo]: [THREE.Node<'vec3'>]) => {
    const at = positionWorld.xz;
    const patch = mx_noise_float(at.mul(0.16)).mul(0.6).add(mx_noise_float(at.mul(0.7)).mul(0.4));
    const tufts = mx_noise_float(at.mul(3.1)).mul(0.5).add(0.5);
    const lush = photo.mul(vec3(0.19, 0.40, 0.12));
    const dry = photo.mul(vec3(0.42, 0.56, 0.22));
    return mix(lush, dry, patch.smoothstep(-0.35, 0.5).mul(0.75).add(tufts.smoothstep(0.45, 1).mul(0.25))).mul(tufts.mul(0.35).add(0.8));
  });

  /** Footway tarmac: faded grey, with newer, darker trenches and stains. */
  const footway = Fn(([photo]: [THREE.Node<'vec3'>]) => {
    const at = positionWorld.xz;
    const stained = mx_noise_float(at.mul(0.45)).smoothstep(0.1, 0.55).mul(0.3);
    const speckle = mx_noise_float(at.mul(5.5)).mul(0.09);
    return photo.mul(vec3(0.90, 0.99, 1.08)).mul(speckle.sub(stained).add(1));
  });

  /** A photographed surface at its real size, with slow brightness drift so repeats don't show. */
  const scanned = async (name: string, options: { bump?: number; rough?: number; drift?: number; gain?: number; glare?: number; finish?: (photo: THREE.Node<'vec3'>) => THREE.Node<'vec3'> } = {}) => {
    const surface = surfaces[name];
    if (!surface) throw new Error(`No texture called "${name}"`);
    const [colour, normal, surfaceMap] = await Promise.all([load(`${name}_c`, true), load(`${name}_n`, false), load(`${name}_r`, false)]);
    const m = new THREE.MeshStandardNodeMaterial();
    const at = uv().div(vec2(...surface.size));
    const drift = mx_noise_float(positionWorld.mul(0.35)).mul(0.6).add(mx_noise_float(positionWorld.mul(1.7)).mul(0.4)).mul(options.drift ?? 0.14).add(options.gain ?? 1);
    const photo = texture(colour, at).rgb;
    m.colorNode = (options.finish?.(photo) ?? photo).mul(tint.rgb).mul(drift);
    m.normalMap = normal;
    normal.repeat.set(1 / surface.size[0], 1 / surface.size[1]);
    m.normalScale.setScalar(options.bump ?? 1);
    const arm = texture(surfaceMap, at);
    m.roughnessNode = arm.g.mul(options.rough ?? 1).clamp(0.05, 1);
    m.aoNode = arm.r;
    m.metalness = 0;
    return dull(m, options.glare ?? 0.45);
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

  const shopglass = new THREE.MeshPhysicalNodeMaterial({ color: 0x000000, roughness: 0.02, transparent: true, ior: 1.75, depthWrite: false });
  // Add reflections at full strength over what's behind, which dims only as the glass turns edge-on.
  shopglass.blending = THREE.CustomBlending;
  shopglass.blendSrc = THREE.OneFactor;
  shopglass.blendDst = THREE.OneMinusSrcAlphaFactor;
  shopglass.opacityNode = normalView.dot(positionViewDirection).abs().oneMinus().pow(4).mul(0.8).add(0.16);

  const inside = new THREE.MeshStandardNodeMaterial({ roughness: 0.85 });
  inside.colorNode = tint.rgb;
  inside.emissiveNode = tint.rgb.mul(vec3(1, 0.88, 0.72)).mul(0.05);
  const lamp = new THREE.MeshBasicNodeMaterial();
  lamp.colorNode = tint.rgb.mul(5);

  const signs = await load('signs', true);
  signs.wrapS = signs.wrapT = THREE.ClampToEdgeWrapping;
  const sign = new THREE.MeshStandardNodeMaterial({ roughness: 0.45, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
  sign.colorNode = tint.rgb;
  sign.opacityNode = texture(signs, uv()).a;

  // Painted joinery, ironwork, timber, lead and clay pots: a colour, with the roughness in the vertex alpha.
  const solid = plain(0.5);
  solid.roughnessNode = tint.a;
  solid.colorNode = tint.rgb.mul(mx_noise_float(positionWorld.mul(3)).mul(0.08).add(mx_noise_float(positionWorld.mul(14)).mul(tint.a.mul(0.3))).add(0.97));

  const stack = async (suffix: string, colour: boolean, size: number) => {
    const map = await assets.stack(MASONRY.map((name) => (name === 'hedge' && suffix === 'r' ? null : `textures/${name}_${suffix}`)), size);
    map.colorSpace = colour ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    map.anisotropy = quality.anisotropy;
    return map;
  };
  const size = quality.smallTextures ? 512 : 1024;
  const [stackColour, stackNormal, stackSurface] = [await stack('c', true, size), await stack('n', false, size), await stack('r', false, size)];
  const masonry = new THREE.MeshStandardNodeMaterial();
  const layer = tint.a.mul(15).round().toInt();
  const isWall = step(tint.a.mul(15), WALLS - 0.5);
  const drift = mx_noise_float(positionWorld.mul(0.35)).mul(0.6).add(mx_noise_float(positionWorld.mul(1.7)).mul(0.4)).mul(0.17).add(0.97);
  const photo = texture(stackColour, uv()).depth(layer).rgb;
  // Brick is the first three layers, and clay tile the seventh.
  const index = tint.a.mul(15);
  const isLayer = (name: string) => step(index.sub(MASONRY.indexOf(name)).abs(), 0.5);
  const fired = step(index, 2.5).add(isLayer('tiles'));
  // Old roofs: lichen and soot have browned the clay, and slate has lost its shine.
  const aged = mix(vec3(1), vec3(0.80, 0.84, 0.88), isLayer('tiles'));
  const bare = mix(photo, photo.pow(vec3(BRICK.depth)).mul(BRICK.tint), fired).mul(aged).mul(tint.rgb).mul(drift);
  // Smooth, pale render shows every streak, so it gets fainter ones.
  masonry.colorNode = mix(bare, weathered(bare, mix(0.30, 0.11, isLayer('render'))), isWall);
  masonry.normalNode = normalMap(texture(stackNormal, uv()).depth(layer), vec2(BRICK.bump));
  const arm = texture(stackSurface, uv()).depth(layer);
  masonry.roughnessNode = arm.g.max(isLayer('slate').mul(0.82)).clamp(0.05, 1);
  masonry.aoNode = arm.r;
  dull(masonry, 0.3);

  const names = ['setts', 'pavers', 'paving', 'asphalt', 'asphalt_old', 'grass'];
  const options: Record<string, Parameters<typeof scanned>[1]> = {
    asphalt: { drift: 0.22, gain: 0.4 }, asphalt_old: { drift: 0.2, gain: 1.45, finish: footway }, paving: { drift: 0.18, gain: 0.72 }, setts: { drift: 0.2, gain: 1.5, bump: 1.2 },
    pavers: { drift: 0.16, gain: 1.1 }, grass: { drift: 0.2, gain: 1, finish: lawn, glare: 0.05 },
  };
  const loaded = await Promise.all(names.map(async (n) => [n, await scanned(n, options[n])] as const));
  const marking = plain(0.7);
  marking.polygonOffset = true;
  marking.polygonOffsetFactor = -1;
  // Paint worn away in patches.
  marking.colorNode = tint.rgb.mul(mx_noise_float(positionWorld.mul(6)).mul(0.35).add(0.8));
  // The Wey is slow and green-brown, with just enough ripple to break up what it reflects.
  const water = new THREE.MeshPhysicalNodeMaterial({ roughness: 0.06, metalness: 0, ior: 1.33 });
  water.colorNode = vec3(0.022, 0.030, 0.018);
  const ripple = (scale: number, speed: number) => mx_noise_float(vec3(positionWorld.x.mul(scale), positionWorld.z.mul(scale), time.mul(speed)));
  const slope = vec3(ripple(1.6, 0.5).add(ripple(5, 0.9).mul(0.4)), ripple(1.7, 0.45).add(ripple(4.6, 0.8).mul(0.4)), 0).mul(0.035);
  water.normalNode = vec3(slope.x, 1, slope.y).normalize().transformDirection(cameraViewMatrix);

  // Road signs and leaves on flat cards. The vertex alpha is 1 for plants, which are lit softly and glow when the sun is behind them.
  const cutouts = await load('cutout', true);
  cutouts.wrapS = cutouts.wrapT = THREE.ClampToEdgeWrapping;
  const cutout = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, alphaTest: 0.42 });
  const sprite = texture(cutouts, uv());
  cutout.colorNode = sprite.rgb.mul(tint.rgb);
  cutout.opacityNode = sprite.a.mul(mix(1, clearOfCamera, tint.a));
  cutout.normalNode = leafNormal;
  cutout.roughnessNode = mix(0.4, 0.75, tint.a);
  const backlit = positionWorld.sub(cameraPosition).normalize().dot(vec3(0.41, 0.74, 0.53)).max(0).pow(2);
  cutout.emissiveNode = sprite.rgb.mul(tint.rgb).mul(backlit.mul(0.3).add(0.02)).mul(tint.a);

  // Repairs, cracks, ironwork and dirt lying on the road, with the vertex alpha as their strength.
  const marks = await load('decals', true);
  marks.wrapS = marks.wrapT = THREE.ClampToEdgeWrapping;
  const decal = new THREE.MeshStandardNodeMaterial({ roughness: 0.8, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const mark = texture(marks, uv());
  decal.colorNode = mark.rgb.mul(tint.rgb);
  decal.opacityNode = mark.a.mul(tint.a);

  const under = plain(0.95);
  under.colorNode = vec3(0.06, 0.058, 0.055);
  const field = dull(plain(0.95), 0.05);
  field.colorNode = mix(vec3(0.045, 0.075, 0.022), vec3(0.09, 0.12, 0.04), mx_noise_float(positionWorld.mul(0.02)).mul(0.5).add(0.5));
  const lantern = plain(0.15);
  const all: Record<string, THREE.MeshStandardNodeMaterial> = { ...Object.fromEntries(loaded), inside, sign, solid, marking, cutout, decal, under, field, lantern, masonry };
  for (const m of Object.values(all)) lit(m);
  return { ...all, glass: lit(glass, false), water: lit(water, false), shopglass: lit(shopglass, false), lamp };
}
