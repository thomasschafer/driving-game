import * as THREE from 'three/webgpu';
import { attribute, cameraPosition, cameraViewMatrix, float, Fn, fract, mix, mx_noise_float, normalMap, normalView, normalWorldGeometry, pmremTexture, positionViewDirection, positionWorld, specularColor, specularColorBlended, specularF90, step, texture, time, uniform, uv, vec2, vec3, vec4 } from 'three/tsl';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import { towardsSun } from '../render/air';
import { UNSEEN } from '../render/reflections';
import { noise } from '../render/noise';
import { leafNormal } from '../render/geometry';
import { clearOfCamera, leafAtlas } from './trees';

/** As in tools/world/bake.py. */
const BAKE_SCALE = 5;
const WEATHER_HEIGHT = 12;
/** A camera set for sunshine shows the shade bluer than eyes do, and one that's left to choose for itself meets it half way, as here. */
const WHITE_BALANCE = vec3(1.06, 1, 0.88);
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
export const BRICK = { depth: uniform(1.15), tint: uniform(new THREE.Color(1.36, 1.50, 1.52)), bump: uniform(1.6) };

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
  const baked = light.rgb.pow(2).mul(BAKE_SCALE).mul(WHITE_BALANCE);
  const openness = baked.dot(vec3(0.2126, 0.7152, 0.0722)).div(OPEN_SKY).clamp(0.02, 1);
  const reflected = pmremTexture(surroundings);

  /**
   * How much a surface shines towards a low sun or sky, as a share of what a smooth one would. Rough ones are full of
   * their own shadows, and without this all of them would turn white against the sun.
   */
  const dull = <M extends THREE.MeshStandardNodeMaterial>(m: M, glare: THREE.Node<'float'>): M => {
    m.setupSpecular = () => {
      const straight = vec3(glare.mul(2).min(1).mul(0.04));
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

  const ground = positionWorld.xz;
  /** Metres along a wall or up a roof, and height, so that patterns run level whichever way it faces. */
  const upright = vec2(positionWorld.xz.dot(vec2(normalWorldGeometry.z.negate(), normalWorldGeometry.x).normalize()), positionWorld.y);
  /** From 0 in the open to 1 where walls or trees hide most of the sky. */
  const enclosed = openness.smoothstep(0.2, 0.75).oneMinus();

  /** Dirt splashed up from the pavement, rain streaks running down, and damp green patches low in the shade. */
  const weathered = Fn(([clean, streaky]: [THREE.Node<'vec3'>, THREE.Node<'float'>]) => {
    const blots = noise(upright.mul(0.9)).toVar();
    const splash = above.mul(-2.6).exp().mul(blots.r.mul(0.3).add(0.7)).mul(0.55);
    const streaks = noise(upright.mul(vec2(4.5, 0.28))).b.smoothstep(0.12, 0.75).mul(streaky);
    const damp = baked.g.smoothstep(0.25, 0.9).oneMinus().mul(above.mul(-0.9).exp()).mul(blots.b.smoothstep(-0.1, 0.6)).mul(0.4);
    const dirty = mix(clean, clean.mul(vec3(0.42, 0.38, 0.33)), splash.add(streaks).clamp(0, 0.75));
    return mix(dirty, clean.dot(vec3(0.33)).mul(vec3(0.42, 0.52, 0.26)), damp);
  });

  /** What grows, by the vertex alpha: 1 for mown lawn, a half for rough verges and meadows, and 0 for the floor of a wood. */
  const rough = tint.a.sub(0.5).abs().mul(2).oneMinus().clamp(0, 1);
  const wooded = tint.a.mul(2).oneMinus().clamp(0, 1);

  /** Grass isn't one green: lush and thin patches metres across, clumps, blades from the photo, dry ends and, up close, daisies and clover. */
  const lawn = Fn(([photo]: [THREE.Node<'vec3'>]) => {
    const wide = noise(ground.mul(0.13)).toVar();
    const clumps = noise(ground.mul(1.3)).toVar();
    // The photo as a share of its own average colour, with less of that share's hue than its brightness.
    const share = photo.div(vec3(0.122, 0.155, 0.032));
    const blades = mix(vec3(share.g), share, 0.5).pow(vec3(1.25));
    const thin = wide.b.mul(1.2).add(clumps.r.mul(0.5)).smoothstep(-0.35, 0.55);
    const green = mix(vec3(0.046, 0.076, 0.014), vec3(0.090, 0.112, 0.033), thin);
    const dry = mix(green, vec3(0.170, 0.150, 0.070), clumps.b.add(wide.g.mul(0.8)).add(rough.mul(0.35)).smoothstep(0.30, 0.80).mul(0.55));
    // Under trees there are last year's leaves, with ivy and moss here and there. The tint of such ground is a dark brown already.
    const litter = mix(vec3(0.165, 0.150, 0.130), vec3(0.060, 0.130, 0.060), clumps.b.add(wide.b.mul(0.7)).smoothstep(-0.05, 0.35));
    const kind = mix(dry, litter, wooded);
    const uneven = mix(float(1), clumps.b.mul(0.7).add(1), rough.max(wooded));
    const flowers = ground.mul(7);
    const cell = flowers.floor();
    const chance = fract(cell.dot(vec2(127.1, 311.7)).sin().mul(43758.5453));
    const off = flowers.fract().sub(vec2(chance.mul(7).fract(), chance.mul(13).fract()).mul(0.7).add(0.15)).length();
    const size = flowers.fwidth().length();
    const daisy = off.smoothstep(0.07, size.mul(0.5).add(0.09)).oneMinus().mul(wooded.oneMinus()).mul(step(0.93, chance.add(wide.r.mul(0.6)).add(clumps.r.mul(0.3)))).mul(size.smoothstep(0.1, 0.45).oneMinus());
    return mix(kind.mul(uneven).mul(blades).mul(clumps.a.mul(0.5).add(clumps.b.mul(0.35)).add(1)), vec3(0.62, 0.62, 0.54), daisy);
  });

  /** From 0 for a road that's just been laid to 1 for one that's bleached and worn. */
  const age = tint.r.smoothstep(0.74, 1.24);

  /** Carriageway: worn aggregate, patches of different ages, spots of oil, and damp and moss where the sun seldom gets. */
  const carriageway = Fn(([photo]: [THREE.Node<'vec3'>]) => {
    const wide = noise(ground.mul(0.09)).toVar();
    const near = noise(ground.mul(0.8)).toVar();
    // The older a road is, which its tint says, the more of its binder has worn away and the more its stones show.
    const stones = photo.div(0.225).pow(mix(float(1.2), float(2), age)).mul(0.225);
    const bleached = wide.b.mul(0.30).add(near.b.mul(0.16)).add(near.a.mul(0.10)).add(1);
    const oil = near.g.smoothstep(0.42, 0.62).mul(wide.r.smoothstep(-0.1, 0.5)).mul(0.35);
    const damp = enclosed.mul(near.b.mul(0.5).add(0.6)).clamp(0, 1).mul(0.30);
    return mix(stones.mul(bleached).mul(vec3(1.06, 1.0, 0.92)), vec3(0.020, 0.020, 0.017), oil.add(damp));
  });

  /** Footway tarmac: faded grey, with newer, darker trenches and stains. */
  const footway = Fn(([photo]: [THREE.Node<'vec3'>]) => {
    const wide = noise(ground.mul(0.21)).toVar();
    const near = noise(ground.mul(1.9)).toVar();
    const stained = wide.r.smoothstep(0.1, 0.55).mul(0.3);
    return photo.mul(vec3(0.93, 0.99, 1.03)).mul(near.a.mul(0.22).add(near.b.mul(0.14)).add(wide.b.mul(0.2)).sub(stained).add(1));
  });

  /** A photographed surface at its real size, with slow brightness drift so repeats don't show. */
  const scanned = async (name: string, options: { bump?: number; rough?: THREE.Node<'float'>; drift?: number; gain?: number; glare?: number; finish?: (photo: THREE.Node<'vec3'>) => THREE.Node<'vec3'> } = {}) => {
    const surface = surfaces[name];
    if (!surface) throw new Error(`No texture called "${name}"`);
    const [colour, normal, surfaceMap] = await Promise.all([load(`${name}_c`, true), load(`${name}_n`, false), load(`${name}_r`, false)]);
    const m = new THREE.MeshStandardNodeMaterial();
    const at = uv().div(vec2(...surface.size));
    const slow = noise(ground.mul(0.35));
    const drift = slow.r.mul(0.6).add(slow.b.mul(0.4)).mul(options.drift ?? 0.14).add(options.gain ?? 1);
    const photo = texture(colour, at).rgb;
    m.colorNode = (options.finish?.(photo) ?? photo).mul(tint.rgb).mul(drift);
    m.normalMap = normal;
    normal.repeat.set(1 / surface.size[0], 1 / surface.size[1]);
    m.normalScale.setScalar(options.bump ?? 1);
    const arm = texture(surfaceMap, at);
    m.roughnessNode = arm.g.mul(options.rough ?? float(1)).clamp(0.05, 1);
    m.aoNode = arm.r;
    m.metalness = 0;
    return dull(m, float(options.glare ?? 0.45));
  };
  const plain = (roughness: number, metalness = 0) => {
    const m = new THREE.MeshStandardNodeMaterial({ roughness, metalness });
    m.colorNode = tint.rgb;
    return m;
  };

  // Upstairs windows: a room behind each, seen in perspective, some with curtains or blinds, behind reflective and slightly wavy glass.
  const glass = new THREE.MeshPhysicalNodeMaterial({ roughness: 0.03, metalness: 0, ior: 1.52 });
  glass.colorNode = Fn(() => {
    const p = uv();
    const random = tint.a;
    const edge = p.x.sub(0.5).abs().mul(2);
    const curtain = step(fract(random.mul(7.3)).mul(0.5).add(0.45), edge).mul(step(0.35, fract(random.mul(3.7))));
    const blind = step(fract(random.mul(11.1)).mul(0.6).add(0.4), p.y).mul(step(0.7, fract(random.mul(5.9))));
    const folds = p.x.mul(60).sin().mul(0.12).add(0.88);
    const cloth = mix(vec3(0.42, 0.40, 0.36), vec3(0.30, 0.22, 0.17), fract(random.mul(17))).mul(folds);
    // The ray that comes through this point of the window, across, up and into the room, whose window is about a metre by one and a quarter.
    const face = normalWorldGeometry;
    const look = positionWorld.sub(cameraPosition);
    const ray = vec3(look.dot(vec3(face.z, 0, face.x.negate())), look.y, look.dot(face).negate().max(0.01)).normalize();
    const from = vec3(p.x.sub(fract(random.mul(23)).mul(0.6).add(0.2)), p.y.mul(1.25).sub(0.45), 0);
    const reach = vec3(1.9, 1.15, 3.6);
    const hits = vec3(reach.x, reach.y, reach.z).sub(from.mul(ray.sign())).div(ray.abs().max(1e-3));
    const nearest = hits.x.min(hits.y).min(hits.z);
    const landing = from.add(ray.mul(nearest));
    const paint = mix(vec3(0.62, 0.58, 0.50), vec3(0.42, 0.48, 0.50), fract(random.mul(29)));
    const level = hits.y.lessThanEqual(nearest).select(ray.y.greaterThan(0).select(vec3(0.7), vec3(0.20, 0.14, 0.09)), paint);
    // Furniture along the back wall, and light that fades away from the window.
    const furniture = step(landing.y, fract(random.mul(31)).mul(0.9).sub(0.75)).mul(step(2.2, landing.z)).mul(step(fract(random.mul(37)).sub(0.7), landing.x)).mul(0.7).oneMinus();
    const room = level.mul(furniture).mul(landing.z.mul(-0.75).exp().mul(0.16).add(0.010));
    return mix(room, cloth.mul(0.55), curtain.max(blind));
  })();
  // No two panes hang quite alike, so each reflects its own bit of the street.
  const hang = noise(vec2(tint.a.mul(97), tint.a.mul(61)));
  const wave = noise(upright.mul(1.7));
  glass.normalNode = normalWorldGeometry.add(vec3(hang.r.add(wave.r.mul(0.35)), hang.g.add(wave.g.mul(0.35)), hang.b).mul(0.028)).normalize().transformDirection(cameraViewMatrix);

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
  const wood = noise(upright.mul(3));
  solid.colorNode = tint.rgb.mul(wood.r.mul(0.08).add(wood.a.mul(tint.a.mul(0.3))).add(0.97));

  // Overhead wires are the only thin dark metal whose normals all point straight up.
  solid.userData[UNSEEN] = tint.b.greaterThan(tint.r).and(tint.b.lessThan(0.03)).and(normalWorldGeometry.y.greaterThan(0.99));

  const stack = async (suffix: string, colour: boolean, size: number) => {
    const map = await assets.stack(MASONRY.map((name) => (`textures/${name}_${suffix}`)), size);
    map.colorSpace = colour ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    map.anisotropy = quality.anisotropy;
    return map;
  };
  const size = quality.smallTextures ? 512 : 1024;
  const [stackColour, stackNormal, stackSurface] = [await stack('c', true, size), await stack('n', false, size), await stack('r', false, size)];
  const masonry = new THREE.MeshStandardNodeMaterial();
  const layer = tint.a.mul(15).round().toInt();
  const isWall = step(tint.a.mul(15), WALLS - 0.5);
  const uneven = noise(upright.mul(0.35)).toVar();
  const drift = uneven.r.mul(0.6).add(uneven.b.mul(0.4)).mul(0.17).add(0.97);
  const photo = texture(stackColour, uv()).depth(layer).rgb;
  // Brick is the first three layers, and clay tile the seventh.
  const index = tint.a.mul(15);
  const isLayer = (name: string) => step(index.sub(MASONRY.indexOf(name)).abs(), 0.5);
  const fired = step(index, 2.5).add(isLayer('tiles'));
  // Old roofs: lichen and soot have browned the clay, and slate has lost its shine.
  const aged = mix(vec3(1), vec3(0.62, 0.64, 0.66), isLayer('tiles'));
  const bare = mix(photo, photo.pow(vec3(BRICK.depth)).mul(BRICK.tint), fired).mul(aged).mul(tint.rgb).mul(drift);
  // Smooth, pale render shows every streak, so it gets fainter ones.
  const isHedge = isLayer('hedge');
  // Clipped hedges: dense and dark low down, thin in places, with this year's paler shoots on top.
  const shoots = normalWorldGeometry.y.smoothstep(0.1, 0.8).mul(0.45).add(uneven.g.smoothstep(-0.1, 0.5).mul(0.4));
  const foliage = photo.mul(mix(vec3(1.25, 1.2, 1.0), vec3(1.9, 1.6, 0.9), shoots)).mul(tint.rgb).mul(uneven.b.mul(0.5).add(1)).mul(above.smoothstep(0, 0.09).mul(0.55).add(0.45));
  masonry.colorNode = mix(mix(bare, weathered(bare, mix(0.30, 0.11, isLayer('render'))), isWall), foliage, isHedge);
  masonry.normalNode = normalMap(texture(stackNormal, uv()).depth(layer), vec2(BRICK.bump));
  const arm = texture(stackSurface, uv()).depth(layer);
  masonry.roughnessNode = arm.g.max(isLayer('slate').mul(0.82)).clamp(0.05, 1);
  masonry.aoNode = arm.r;
  // Leaves glow where the sun is behind them.
  masonry.emissiveNode = foliage.mul(vec3(1.0, 1.1, 0.25)).mul(arm.r).mul(openness).mul(towardsSun.pow(2).mul(0.35)).mul(isHedge);
  dull(masonry, mix(float(0.3), float(0.06), isHedge));

  const names = ['setts', 'pavers', 'paving', 'asphalt', 'asphalt_old', 'grass'];
  const options: Record<string, Parameters<typeof scanned>[1]> = {
    asphalt: { drift: 0.1, gain: 0.24, finish: carriageway, rough: mix(float(0.82), float(1), age) }, asphalt_old: { drift: 0.2, gain: 1.45, finish: footway }, paving: { drift: 0.18, gain: 0.72 }, setts: { drift: 0.2, gain: 1.5, bump: 1.2 },
    pavers: { drift: 0.16, gain: 1.1 }, grass: { drift: 0.2, gain: 1, finish: lawn, glare: 0.12 },
  };
  const loaded = await Promise.all(names.map(async (n) => [n, await scanned(n, options[n])] as const));
  const marking = plain(0.7);
  marking.polygonOffset = true;
  marking.polygonOffsetFactor = -1;
  // Paint worn away in patches.
  const worn = noise(ground.mul(6));
  marking.colorNode = tint.rgb.mul(worn.b.mul(0.35).add(worn.a.mul(0.2)).add(0.8));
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
  // The first two sprites of the atlas, of hedge and shrub, are drawn from a photographed birch bough in the leaf atlas instead, whose leaves are small.
  const [spriteWide, spriteTall] = [392 / 2048, 384 / 2048];
  const which = uv().x.div(spriteWide).floor();
  const leafy = step(which, 1.5).mul(step(uv().y.oneMinus(), spriteTall));
  const inSprite = vec2(uv().x.sub(which.mul(spriteWide)).div(384 / 2048), uv().y.sub(1 - spriteTall).div(spriteTall));
  const bough = texture(await leafAtlas(assets, quality), vec2(mix(inSprite.x, inSprite.x.oneMinus(), which), inSprite.y).add(vec2(3, 1)).div(4));
  const turned = noise(inSprite.mul(11)).toVar();
  const sprite = mix(texture(cutouts, uv()), vec4(bough.rgb.mul(bough.g.div(0.13).clamp(0.1, 2.4).pow(0.7)), bough.a), leafy);
  // Painted plants are paler and bluer than real ones.
  dull(cutout, mix(float(1), float(0.08), tint.a));
  const painted = sprite.rgb.mul(tint.rgb).mul(mix(vec3(1), vec3(0.80, 0.70, 0.46), tint.a));
  cutout.colorNode = painted;
  cutout.opacityNode = sprite.a.mul(mix(1, clearOfCamera, tint.a));
  cutout.normalNode = leafNormal.add(turned.rgb.mul(leafy.mul(1.6))).normalize();
  cutout.roughnessNode = mix(0.4, 0.75, tint.a);
  const backlit = towardsSun.pow(2);
  cutout.emissiveNode = painted.mul(backlit.mul(0.3).add(0.02)).mul(tint.a);

  // Repairs, cracks, ironwork and dirt lying on the road, with the vertex alpha as their strength.
  const marks = await load('decals', true);
  marks.wrapS = marks.wrapT = THREE.ClampToEdgeWrapping;
  const decal = new THREE.MeshStandardNodeMaterial({ roughness: 0.8, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const mark = texture(marks, uv());
  decal.colorNode = mark.rgb.mul(tint.rgb).mul(noise(ground.mul(2.5)).a.mul(0.5).add(1));
  decal.opacityNode = mark.a.mul(tint.a);
  // Bitumen, which is the darkest of them, shines.
  decal.roughnessNode = mark.g.smoothstep(0.002, 0.02).mul(0.35).add(0.5);
  dull(decal, float(0.45));

  const under = plain(0.95);
  under.colorNode = vec3(0.06, 0.058, 0.055);
  const field = dull(plain(0.95), float(0.05));
  field.colorNode = mix(vec3(0.048, 0.074, 0.018), vec3(0.090, 0.112, 0.034), noise(ground.mul(0.02)).b.mul(0.7).add(0.5));
  const lantern = plain(0.15);
  const all: Record<string, THREE.MeshStandardNodeMaterial> = { ...Object.fromEntries(loaded), inside, sign, solid, marking, cutout, decal, under, field, lantern, masonry };
  for (const m of Object.values(all)) lit(m);
  return { ...all, glass: lit(glass, false), water: lit(water, false), shopglass: lit(shopglass, false), lamp };
}
