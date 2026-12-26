import * as THREE from 'three/webgpu';
import { attribute, cameraPosition, cameraViewMatrix, cos, float, Fn, fract, frameId, mix, mx_noise_float, normalGeometry, positionGeometry, positionPrevious, positionViewDirection, positionWorld, screenCoordinate, sin, step, texture, time, uv, varying, vec2, vec3 } from 'three/tsl';
import { towardsSun } from '../render/air';
import { dull } from '../render/dull';
import { noise } from '../render/noise';
import { dequantised } from '../render/geometry';
import type { Assets } from '../assets';
import type { Quality } from '../quality';

/** [x, y, ground height, tree height, crown width] */
type Placement = readonly [number, number, number, number, number];

/** The kinds of tree in tools/world/trees.py, and the kind that stands in for each from far away. */
const KINDS = { lime: 'lime', oak: 'lime', birch: 'birch', conifer: 'conifer', willow: 'willow', plum: 'plum' } as const;
type Kind = keyof typeof KINDS;
type Plan = Record<Kind, Placement[]>;
interface Placed {
  readonly kind: Kind;
  readonly at: Placement;
}
/** Metres within which trees near the route get their detailed model, and within which that applies even behind the camera. */
const DETAILED_TO = 85;
const ALL_ROUND = 30;
/** How much further away a detailed tree has to go before it's simplified again, so that none flickers between the two. */
const SLACK = 6;
/** Over these last metres before that, each model shows through the other, so that a tree doesn't change shape all at once. */
const BLEND = 14;
/** Metres along each side of the blocks that simple trees are drawn in. */
const BLOCK = 256;
/** Simple trees are all drawn to this distance, and fewer and fewer beyond it: from far away a wood is one canopy. */
const WHOLE_TO = 300;
const FEWEST = 0.1;
/** Room for detailed trees of each kind. In a thicker wood than that, some stay simple. */
const MOST_DETAILED = 700;
/** Frames between looking at how many distant trees to draw. */
const RECOUNT = 20;
/** Alpha-test cut-off, matched by the coverage-preserving mipmap builder so distant crowns keep the same density. */
const ALPHA_TEST = 0.44;
/** Cells across each axis of leaves.webp (4 x 4 grid of power-of-two tiles). */
const ATLAS_GRID = 4;
/** Where a point is as the sun sees it, in metres across its light. */
const ACROSS_SUN = (at: THREE.Node<'vec3'>) => vec2(at.dot(vec3(-0.788, 0, 0.615)), at.dot(vec3(0.456, -0.670, 0.585)));
/** The level that noise has to stay below for leaves to stop the sun. Lower lets more through. */
const GAPS = 0.24;
/** How far leaves turn from the way that their part of the crown faces, which is what makes a crown glitter instead of looking moulded. */
const LEAF_TILT = 1.5;
/** The share of the sun that reaches the outermost leaves through others. */
const FILTERED = 0.5;

/**
 * 1 or 0 for each pixel, with fewer 1s the closer a leaf is to the camera and none within CLEAR metres, so that a crown the
 * camera ends up in thins out instead of filling the screen. Multiply it into an opacity that has an alpha test.
 */
const [CLEAR, WHOLE] = [1.5, 4.5];
// It changes with every frame, so that anti-aliasing blends it into an even fade.
const speckle = fract(fract(screenCoordinate.xy.add(float(frameId.mod(64)).mul(5.588238)).dot(vec2(0.06711056, 0.00583715))).mul(52.9829189));
export const clearOfCamera = step(speckle.add(0.001), positionWorld.distance(cameraPosition).smoothstep(CLEAR, WHOLE).mul(1.002));

export interface Trees {
  readonly root: THREE.Group;
  update(camera: THREE.Camera): void;
}

/**
 * Build explicit mipmaps for the leaf atlas, scaling each cell's alpha at every mip level so the share of pixels passing
 * ALPHA_TEST matches mip 0. Prevents distant canopies from thinning out or swelling into solid blobs.
 */
function coverageMipmaps(source: THREE.Texture, anisotropy: number): THREE.DataTexture {
  const bitmap = source.image as ImageBitmap;
  const size = bitmap.width;
  if (size !== bitmap.height || (size & (size - 1)) !== 0 || size < ATLAS_GRID * 4) {
    throw new Error(`leaves.webp must be a square power-of-two texture (got ${bitmap.width}x${bitmap.height})`);
  }
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Could not get a 2D canvas to build leaf mipmaps');
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  source.dispose();

  const mip0 = new Uint8Array(context.getImageData(0, 0, size, size).data);
  const threshold = Math.round(ALPHA_TEST * 255);
  const baseCell = size / ATLAS_GRID;
  const targetCoverage = new Float32Array(ATLAS_GRID * ATLAS_GRID);
  for (let cy = 0; cy < ATLAS_GRID; cy++) {
    for (let cx = 0; cx < ATLAS_GRID; cx++) {
      let covered = 0;
      const y0 = cy * baseCell;
      const x0 = cx * baseCell;
      for (let y = y0; y < y0 + baseCell; y++) {
        for (let x = x0; x < x0 + baseCell; x++) {
          if (mip0[(y * size + x) * 4 + 3]! >= threshold) covered++;
        }
      }
      targetCoverage[cy * ATLAS_GRID + cx] = covered / (baseCell * baseCell);
    }
  }

  const mipmaps: { data: Uint8Array; width: number; height: number }[] = [{ data: mip0, width: size, height: size }];
  let prev = mip0;
  let prevSize = size;
  while (prevSize > 1) {
    const nextSize = prevSize >> 1;
    const next = new Uint8Array(nextSize * nextSize * 4);
    for (let y = 0; y < nextSize; y++) {
      for (let x = 0; x < nextSize; x++) {
        let r = 0;
        let g = 0;
        let b = 0;
        let aSum = 0;
        let wSum = 0;
        for (let oy = 0; oy < 2; oy++) {
          for (let ox = 0; ox < 2; ox++) {
            const p = ((y * 2 + oy) * prevSize + (x * 2 + ox)) * 4;
            const a = prev[p + 3]!;
            const w = a > 0 ? a : 1;
            r += prev[p]! * w;
            g += prev[p + 1]! * w;
            b += prev[p + 2]! * w;
            wSum += w;
            aSum += a;
          }
        }
        const q = (y * nextSize + x) * 4;
        next[q] = Math.round(r / wSum);
        next[q + 1] = Math.round(g / wSum);
        next[q + 2] = Math.round(b / wSum);
        next[q + 3] = Math.round(aSum * 0.25);
      }
    }

    // Preserve per-cell alpha-test coverage while each cell still has at least 2 x 2 texels, using an alpha histogram for speed.
    const cellSize = nextSize / ATLAS_GRID;
    if (cellSize >= 2) {
      const hist = new Uint32Array(256);
      for (let cy = 0; cy < ATLAS_GRID; cy++) {
        for (let cx = 0; cx < ATLAS_GRID; cx++) {
          const target = targetCoverage[cy * ATLAS_GRID + cx]!;
          if (target <= 0) continue;
          const y0 = cy * cellSize;
          const x0 = cx * cellSize;
          const targetCount = target * cellSize * cellSize;
          hist.fill(0);
          for (let y = y0; y < y0 + cellSize; y++) {
            const row = y * nextSize;
            for (let x = x0; x < x0 + cellSize; x++) hist[next[(row + x) * 4 + 3]!]!++;
          }
          let lo = 0.6;
          let hi = 2.4;
          for (let stepIdx = 0; stepIdx < 12; stepIdx++) {
            const mid = (lo + hi) * 0.5;
            const minA = Math.max(14, Math.ceil(threshold / mid));
            let covered = 0;
            for (let a = minA; a < 256; a++) covered += hist[a]!;
            if (covered < targetCount) lo = mid;
            else hi = mid;
          }
          const scale = (lo + hi) * 0.5;
          for (let y = y0; y < y0 + cellSize; y++) {
            const row = y * nextSize;
            for (let x = x0; x < x0 + cellSize; x++) {
              const idx = (row + x) * 4 + 3;
              const a = next[idx]!;
              next[idx] = a < 14 ? 0 : Math.min(255, Math.round(a * scale));
            }
          }
          // Preserve leafy RGB micro-contrast across mid-distance mip levels (box downsampling otherwise averages tufts into flat clay).
          if (cellSize >= 16 && cellSize <= 128) {
            const copy = new Uint8Array(cellSize * cellSize * 3);
            for (let ly = 0; ly < cellSize; ly++) {
              const row = (y0 + ly) * nextSize;
              for (let lx = 0; lx < cellSize; lx++) {
                const p = (row + x0 + lx) * 4;
                const d = (ly * cellSize + lx) * 3;
                copy[d] = next[p]!;
                copy[d + 1] = next[p + 1]!;
                copy[d + 2] = next[p + 2]!;
              }
            }
            const amount = cellSize <= 64 ? 0.38 : 0.28;
            for (let ly = 1; ly < cellSize - 1; ly++) {
              const row = (y0 + ly) * nextSize;
              for (let lx = 1; lx < cellSize - 1; lx++) {
                const p = (row + x0 + lx) * 4;
                if (next[p + 3]! < 32) continue;
                const c = (ly * cellSize + lx) * 3;
                const l = c - 3;
                const r = c + 3;
                const u = c - cellSize * 3;
                const b = c + cellSize * 3;
                for (let ch = 0; ch < 3; ch++) {
                  const mid = copy[c + ch]!;
                  const avg = (copy[l + ch]! + copy[r + ch]! + copy[u + ch]! + copy[b + ch]!) * 0.25;
                  next[p + ch] = Math.max(0, Math.min(255, Math.round(mid + (mid - avg) * amount)));
                }
              }
            }
          }
        }
      }
    }

    mipmaps.push({ data: next, width: nextSize, height: nextSize });
    prev = next;
    prevSize = nextSize;
  }

  const map = new THREE.DataTexture(mip0, size, size, THREE.RGBAFormat);
  map.mipmaps = mipmaps as unknown as THREE.Texture['mipmaps'];
  map.generateMipmaps = false;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.magFilter = THREE.LinearFilter;
  map.anisotropy = anisotropy;
  map.colorSpace = THREE.SRGBColorSpace;
  map.flipY = false;
  map.needsUpdate = true;
  return map;
}

/**
 * Pack base + extra shape variants (same vertex/index topology) into a single InterleavedBuffer so every tree stays well
 * within WebGPU's 8-vertex-buffer limit while drawing multiple crown shapes in one draw.
 */
function packVariants(base: THREE.BufferGeometry, extras: readonly THREE.BufferGeometry[], label: string): THREE.BufferGeometry {
  const baseIdx = base.index;
  const basePos = base.getAttribute('position');
  const baseNrm = base.getAttribute('normal');
  const baseUv = base.getAttribute('uv');
  const baseCol = base.getAttribute('color');
  const count = basePos?.count ?? 0;
  if (!baseIdx || !basePos || !baseNrm || !baseUv || !baseCol || count === 0) throw new Error(`${label} base geometry is incomplete`);
  const extraAttrs = extras.map((extra, i) => {
    const extraIdx = extra.index;
    const pos = extra.getAttribute('position');
    const nrm = extra.getAttribute('normal');
    const col = extra.getAttribute('color');
    if (!extraIdx || !pos || !nrm || !col) throw new Error(`${label} variant ${i + 1} is missing attributes`);
    if (pos.count !== count || extraIdx.count !== baseIdx.count) {
      throw new Error(`${label} variant ${i + 1} topology mismatch: ${pos.count}/${extraIdx.count} vs ${count}/${baseIdx.count}`);
    }
    return { pos, nrm, col };
  });

  // Base: position(3) + normal(3) + uv(2) + color(4) = 12 floats; each extra variant: posOpen(4) + normal(3) = 7 floats.
  const stride = 12 + extraAttrs.length * 7;
  const data = new Float32Array(count * stride);
  for (let v = 0; v < count; v++) {
    let o = v * stride;
    data[o++] = basePos.getX(v);
    data[o++] = basePos.getY(v);
    data[o++] = basePos.getZ(v);
    data[o++] = baseNrm.getX(v);
    data[o++] = baseNrm.getY(v);
    data[o++] = baseNrm.getZ(v);
    data[o++] = baseUv.getX(v);
    data[o++] = baseUv.getY(v);
    data[o++] = baseCol.getX(v);
    data[o++] = baseCol.getY(v);
    data[o++] = baseCol.getZ(v);
    data[o++] = baseCol.getW(v);
    for (const e of extraAttrs) {
      data[o++] = e.pos.getX(v);
      data[o++] = e.pos.getY(v);
      data[o++] = e.pos.getZ(v);
      data[o++] = e.col.getZ(v);
      data[o++] = e.nrm.getX(v);
      data[o++] = e.nrm.getY(v);
      data[o++] = e.nrm.getZ(v);
    }
  }
  const buffer = new THREE.InterleavedBuffer(data, stride);
  const packed = new THREE.BufferGeometry();
  packed.setIndex(baseIdx);
  packed.setAttribute('position', new THREE.InterleavedBufferAttribute(buffer, 3, 0));
  packed.setAttribute('normal', new THREE.InterleavedBufferAttribute(buffer, 3, 3));
  packed.setAttribute('uv', new THREE.InterleavedBufferAttribute(buffer, 2, 6));
  packed.setAttribute('color', new THREE.InterleavedBufferAttribute(buffer, 4, 8));
  extraAttrs.forEach((_, i) => {
    const n = i + 1;
    const baseOff = 12 + i * 7;
    packed.setAttribute(`pose${n}`, new THREE.InterleavedBufferAttribute(buffer, 4, baseOff));
    packed.setAttribute(`norm${n}`, new THREE.InterleavedBufferAttribute(buffer, 3, baseOff + 4));
  });
  return packed;
}

/** Deterministic crown shape variant (0 or 1) for a tree's position; far_lime adds 2 for oaks so they use oak shape & leaves. */
function variantOf(kind: Kind, [x, y]: Placement, farShared: boolean): number {
  const shape = kind === 'lime' || kind === 'oak' ? (Math.floor(Math.abs(x * 1.37 + y * 2.13)) & 1) : 0;
  return farShared && kind === 'oak' ? 2 + shape : shape;
}

let atlas: Promise<THREE.DataTexture> | undefined;

/** The leaf atlas, which everything leafy shares. */
export function leafAtlas(assets: Assets, quality: Quality): Promise<THREE.DataTexture> {
  atlas ??= assets.texture('textures/leaves', true).then((map) => coverageMipmaps(map, Math.min(4, quality.anisotropy)));
  return atlas;
}

/** Every tree the LIDAR found: detailed ones near the route, simple ones beyond. */
export async function loadTrees(assets: Assets, quality: Quality): Promise<Trees> {
  const [{ scene }, places, leafMap, barkMap] = await Promise.all([
    assets.model('trees.glb'),
    assets.json<Plan>('world/trees.json'),
    leafAtlas(assets, quality),
    assets.texture('textures/bark_c', true),
  ]);
  barkMap.wrapS = barkMap.wrapT = THREE.RepeatWrapping;
  barkMap.anisotropy = quality.anisotropy;

  /** Build the shared bark + leaf material for 1, 2, or 4 crown-shape variants per draw call. */
  const makeMaterial = (variants: 1 | 2 | 4): THREE.MeshStandardNodeMaterial => {
    const material = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, alphaTest: ALPHA_TEST });
    const paint = attribute<'vec4'>('color', 'vec4');
    const isBark = paint.r;
    const instPos = attribute<'vec4'>('instPos', 'vec4'); // (x, y, z, yaw)
    const instMeta = attribute<'vec4'>('instMeta', 'vec4'); // (scaleXZ, scaleY, share, variant)
    const scaleXZ = instMeta.x;
    const scaleY = instMeta.y;
    const share = instMeta.z;
    const variant = instMeta.w;
    let localPos: THREE.Node<'vec3'> = positionGeometry;
    let localNorm: THREE.Node<'vec3'> = normalGeometry;
    let openness: THREE.Node<'float'> = paint.b;
    let leafUv: THREE.Node<'vec2'> = uv();

    if (variants === 2) {
      const v1 = step(0.5, variant);
      const pose1 = attribute<'vec4'>('pose1', 'vec4');
      localPos = mix(positionGeometry, pose1.xyz, v1);
      localNorm = mix(normalGeometry, attribute<'vec3'>('norm1', 'vec3'), v1).normalize();
      openness = mix(paint.b, pose1.w, v1);
    } else if (variants === 4) {
      const w1 = step(0.5, variant).mul(step(variant, 1.5));
      const w2 = step(1.5, variant).mul(step(variant, 2.5));
      const w3 = step(2.5, variant);
      const w0 = float(1).sub(w1).sub(w2).sub(w3);
      const pose1 = attribute<'vec4'>('pose1', 'vec4');
      const pose2 = attribute<'vec4'>('pose2', 'vec4');
      const pose3 = attribute<'vec4'>('pose3', 'vec4');
      localPos = positionGeometry.mul(w0).add(pose1.xyz.mul(w1)).add(pose2.xyz.mul(w2)).add(pose3.xyz.mul(w3));
      localNorm = normalGeometry.mul(w0)
        .add(attribute<'vec3'>('norm1', 'vec3').mul(w1))
        .add(attribute<'vec3'>('norm2', 'vec3').mul(w2))
        .add(attribute<'vec3'>('norm3', 'vec3').mul(w3))
        .normalize();
      openness = paint.b.mul(w0).add(pose1.w.mul(w1)).add(pose2.w.mul(w2)).add(pose3.w.mul(w3));
      // Oak cells lie one row below lime cells in the 4 x 4 atlas (v offset -0.25).
      leafUv = uv().sub(vec2(0, step(1.5, variant).mul(0.25)));
    }

    const cy = cos(instPos.w);
    const sy = sin(instPos.w);
    const rotateY = (v: THREE.Node<'vec3'>) => vec3(v.x.mul(cy).add(v.z.mul(sy)), v.y, v.z.mul(cy).sub(v.x.mul(sy)));
    const scaledPos = vec3(localPos.x.mul(scaleXZ), localPos.y.mul(scaleY), localPos.z.mul(scaleXZ));
    const sway = sin(time.mul(1.3).add(instPos.x.mul(0.25)).add(localPos.x.mul(9)).add(localPos.z.mul(7)))
      .mul(0.0045).mul(scaleY).mul(localPos.y).mul(openness.mul(0.55).add(0.45)).mul(isBark.oneMinus());
    const worldPos = rotateY(scaledPos).add(instPos.xyz).add(vec3(sway, 0, sway.mul(0.6)));
    // Transform normal by inverse scale and instance yaw so non-uniform tree widths light accurately.
    const invNorm = vec3(localNorm.x.div(scaleXZ.max(0.01)), localNorm.y.div(scaleY.max(0.01)), localNorm.z.div(scaleXZ.max(0.01))).normalize();
    const vWorldNorm = varying(rotateY(invNorm), 'vTreeWorldNorm');
    const vLocalY = varying(localPos.y, 'vTreeLocalY');
    const vOpenness = varying(openness, 'vTreeOpenness');
    const vLeafUv = varying(leafUv, 'vTreeLeafUv');

    const leaf = texture(leafMap, vLeafUv);
    // Dark furrowed bark, slightly mossy/weathered near the ground and deeper under the canopy.
    const footDark = vLocalY.smoothstep(0.0, 0.14).mul(0.25).add(0.75);
    const furrows = texture(barkMap, uv().mul(vec2(2, 9))).rgb;
    const rough = mix(furrows, vec3(furrows.g), 0.55).mul(vec3(0.94, 0.90, 0.84)).mul(footDark);
    // Birches peel to silvery white, with dark horizontal lenticel bands and a dark fissured foot.
    const bands = mx_noise_float(vec3(positionWorld.x.mul(2), positionWorld.y.mul(9), positionWorld.z.mul(2))).smoothstep(0.12, 0.42);
    const papery = mix(vec3(0.62, 0.60, 0.55), vec3(0.06, 0.055, 0.05), bands.max(vLocalY.smoothstep(0.02, 0.11).oneMinus().mul(0.85)));
    const trunk = mix(rough, papery, paint.g);

    // A detailed tree has its share of the pixels here, from 0 to 1. A simple one has 2 more than the share that it leaves to the other.
    const isSimple = step(1.5, share);
    const shown = mix(step(speckle.add(0.001), share), step(share.sub(2), speckle), isSimple);

    // Sunlit outside, green shaded interior (light transmits and bounces between leaves instead of crushing to black).
    const tilt = noise(vLeafUv.mul(44));
    const worldN = vWorldNorm.normalize().add(vec3(tilt.r, tilt.g, tilt.b).mul(isBark.oneMinus().mul(LEAF_TILT))).normalize();
    const depth = vOpenness.mul(0.64).add(0.34);
    const outerWarm = mix(vec3(1.02, 0.94, 0.85), vec3(1.12, 0.96, 0.80), vOpenness);
    // Simple trees show only the outsides of their crowns, which would leave them paler than detailed ones.
    // Leaves face every way, so some catch the sun and others are nearly black, which a crown's smooth shape doesn't show by itself.
    const crisp = leaf.g.div(0.125).clamp(0.1, 2.4).pow(0.6);
    const green = leaf.rgb.mul(crisp).mul(0.80).mul(depth).mul(outerWarm).mul(mix(vec3(1), vec3(0.80, 0.76, 0.70), isSimple));
    const toned = attribute<'vec3'>('instTone', 'vec3');
    material.colorNode = mix(green, trunk, isBark).mul(varying(toned, 'vTreeTone'));
    // Sun filters through a crown, so leaves in its shade keep some, more of it further out. All or nothing would pick out single cards.
    material.receivedShadowNode = Fn(([shade]: [THREE.Node<'vec3'>]) => mix(shade, vec3(1), vOpenness.mul(FILTERED).mul(isBark.oneMinus()))) as unknown as typeof material.receivedShadowNode;
    // Light from the sky above and, greener and dimmer, from sunlit grass and other leaves below.
    material.lightMapNode = mix(mix(vec3(0.62, 0.78, 0.30), vec3(0.60, 0.64, 0.52), isBark), vec3(1.35, 1.55, 1.75), worldN.y.mul(0.5).add(0.5));
    material.setupEnvironment = () => null;
    material.aoNode = mix(vOpenness.mul(0.46).add(0.30), vOpenness.mul(0.65).add(0.28), isBark);
    material.opacityNode = mix(leaf.a.mul(clearOfCamera), 1, isBark).mul(shown);

    // Leaves are lit as part of their crown lobes while guarded against grazing sky-mirror glints.
    const viewN = worldN.transformDirection(cameraViewMatrix).normalize();
    material.normalNode = viewN.add(positionViewDirection.mul(viewN.dot(positionViewDirection).oneMinus().mul(0.55))).normalize();
    material.roughnessNode = mix(float(0.80), float(0.95), isBark);

    // Warm chlorophyll-filtered translucency towards the sun plus subtle green multi-scatter bounce in shaded crowns.
    const backlit = towardsSun.pow(2.4);
    const thin = vOpenness.smoothstep(0.18, 0.90);
    const scatter = vec3(0.95, 1.12, 0.32).mul(backlit.mul(0.26).mul(thin)).add(vec3(0.025, 0.038, 0.016));
    material.emissiveNode = green.mul(scatter).mul(isBark.oneMinus());

    material.positionNode = Fn(() => {
      positionPrevious.assign(worldPos);
      return worldPos;
    })();
    material.castShadowPositionNode = worldPos;
    // Sunlight finds ways between the leaves. The gaps are the same all the way through a crown, or other leaves would fill them.
    const flecks = noise(ACROSS_SUN(positionWorld).mul(1.1));
    material.maskShadowNode = isBark.greaterThan(0.5).or(flecks.b.lessThan(GAPS));
    return dull(material, float(0.12));
  };

  const materials = { 1: makeMaterial(1), 2: makeMaterial(2), 4: makeMaterial(4) };

  scene.updateMatrixWorld(true);
  const model = (name: string) => {
    const mesh = scene.getObjectByName(name);
    if (!(mesh instanceof THREE.Mesh)) throw new Error(`trees.glb has no ${name}`);
    return dequantised(mesh.geometry as THREE.BufferGeometry, mesh.matrixWorld);
  };
  const kinds = Object.keys(KINDS) as Kind[];
  const nearModels = new Map(kinds.map((kind) => [kind, model(`near_${kind}`)]));
  nearModels.set('lime', packVariants(nearModels.get('lime')!, [model('near_lime_b')], 'near_lime'));
  nearModels.set('oak', packVariants(nearModels.get('oak')!, [model('near_oak_b')], 'near_oak'));

  const farModels = new Map<Kind, THREE.BufferGeometry>(Object.values(KINDS).map((kind) => [kind, model(`far_${kind}`)]));
  farModels.set('lime', packVariants(farModels.get('lime')!, [model('far_lime_b'), model('far_oak'), model('far_oak_b')], 'far_lime'));

  const root = new THREE.Group();
  root.matrixWorldAutoUpdate = false;
  const writeTone = (groveObj: Grove, slot: number, at: Placement) => {
    const { r, g, b } = tone(at);
    groveObj.instTone.setXYZ(slot, r, g, b);
    groveObj.instTone.needsUpdate = true;
  };
  /** Write one tree's pose into a grove slot; scale 0 hides the slot. */
  const writePose = (groveObj: Grove, slot: number, at: Placement, visible: boolean, share: number, variant: number) => {
    const [x, y, z, height, width] = at;
    const yaw = (x * 13.7 + y * 7.1) % 6.283;
    groveObj.instPos.setXYZW(slot, x, z - 0.1, -y, yaw);
    groveObj.instMeta.setXYZW(slot, visible ? width / 0.7 : 0, visible ? height : 0, share, variant);
    groveObj.instPos.needsUpdate = groveObj.instMeta.needsUpdate = true;
  };
  /** Room for some trees of one kind. */
  const grove = (baseModel: THREE.BufferGeometry, room: number, shadows: boolean, variantCount: 1 | 2 | 4): Grove => {
    // The model's own data is shared, while each mesh owns its per-instance pose and (share, variant) attributes.
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setIndex(baseModel.index);
    for (const [name, values] of Object.entries(baseModel.attributes)) geometry.setAttribute(name, values);
    const instPos = new THREE.InstancedBufferAttribute(new Float32Array(room * 4), 4);
    const metaInit = new Float32Array(room * 4);
    for (let i = 0; i < room; i++) metaInit[i * 4 + 2] = 2;
    const instMeta = new THREE.InstancedBufferAttribute(metaInit, 4);
    geometry.setAttribute('instPos', instPos);
    geometry.setAttribute('instMeta', instMeta);
    const instTone = new THREE.InstancedBufferAttribute(new Float32Array(room * 3).fill(1), 3);
    geometry.setAttribute('instTone', instTone);
    geometry.instanceCount = room;
    // Not an InstancedMesh, whose shader depends on how many it holds: each block of trees would have to compile its own.
    const mesh = new THREE.Mesh(geometry, materials[variantCount]);
    mesh.castShadow = mesh.receiveShadow = shadows;
    root.add(mesh);
    return { mesh, geometry, instPos, instMeta, instTone };
  };
  /** Simple trees, one mesh for each kind in a block. */
  const woods: Wood[] = [...blocks(places)].map(([key, trees]) => {
    const farKind = key.slice(0, key.indexOf(' ')) as Kind;
    const g = grove(farModels.get(farKind)!, trees.length, true, farKind === 'lime' ? 4 : 1);
    const standing = trees.map(({ kind, at }, slot): Standing => {
      const farVariant = variantOf(kind, at, true);
      writeTone(g, slot, at);
      writePose(g, slot, at, true, 2, farVariant);
      return { kind, at, slot, farVariant, detail: undefined, share: 0 };
    });
    const sphere = around(trees);
    g.geometry.boundingSphere = sphere;
    return { grove: g, trees: standing, sphere, detailed: 0 };
  });

  // Each kind has one mesh of detailed trees, whose slots go to whichever trees are close. A tree keeps its slot while it's
  // close, because temporal anti-aliasing compares every slot with where it was in the last frame.
  const detailed = new Map(kinds.map((kind) => {
    const variantCount: 1 | 2 | 4 = kind === 'lime' || kind === 'oak' ? 2 : 1;
    const g = grove(nearModels.get(kind)!, Math.max(1, Math.min(places[kind].length, MOST_DETAILED)), true, variantCount);
    g.mesh.frustumCulled = false;
    // Starting with one empty slot gets each kind ready to draw while the game loads, not when the first one comes near.
    g.geometry.instanceCount = 1;
    return [kind, { grove: g, free: [0] as number[] }] as const;
  }));
  const ahead = new THREE.Vector3();
  const reach = DETAILED_TO * quality.treeRange;
  // Low quality has no temporal smoothing over static screen-space dither, so swap cleanly at reach (hysteresis via SLACK avoids flicker).
  const blend = quality.effects ? BLEND : 0;
  const whole = WHOLE_TO * quality.woodland;
  let frame = 0;

  /** Swap the trees of one block between simple and detailed. */
  const swap = (wood: Wood, position: THREE.Vector3) => {
    for (const tree of wood.trees) {
      const [dx, dz] = [tree.at[0] - position.x, -tree.at[1] - position.z];
      const gap = Math.hypot(dx, dz);
      const slack = tree.detail === undefined ? 0 : SLACK;
      const wanted = gap < ALL_ROUND + slack || (gap < reach + slack && dx * ahead.x + dz * ahead.z > gap * (tree.detail === undefined ? 0.2 : 0));
      const { grove: det, free } = detailed.get(tree.kind)!;
      if (wanted && tree.detail === undefined) {
        tree.detail = free.pop() ?? (det.geometry.instanceCount < det.instMeta.count ? det.geometry.instanceCount++ : undefined);
        if (tree.detail === undefined) continue;
        wood.detailed++;
        writeTone(det, tree.detail, tree.at);
        writePose(det, tree.detail, tree.at, true, 0, variantOf(tree.kind, tree.at, false));
      }
      const close = wanted && tree.detail !== undefined;
      const share = close ? (blend > 0 ? Math.min(1, Math.max(0, (reach - gap) / blend)) : 1) : 0;
      if (tree.detail !== undefined && (share !== tree.share || share === 0)) {
        det.instMeta.setZ(tree.detail, share);
        det.instMeta.needsUpdate = true;
      }
      if (!close && tree.detail !== undefined) {
        det.instMeta.setXY(tree.detail, 0, 0);
        det.instMeta.needsUpdate = true;
        free.push(tree.detail);
        tree.detail = undefined;
        wood.detailed--;
      }
      if (share === tree.share) continue;
      writePose(wood.grove, tree.slot, tree.at, share < 1, 2 + share, tree.farVariant);
      tree.share = share;
    }
  };
  return {
    root,
    update(camera) {
      camera.getWorldDirection(ahead);
      const recount = frame++ % RECOUNT === 0;
      for (const wood of woods) {
        const { sphere, grove: { geometry, mesh } } = wood;
        const gap = Math.hypot(sphere.center.x - camera.position.x, sphere.center.z - camera.position.z) - sphere.radius;
        if (gap < reach || wood.detailed > 0) swap(wood, camera.position);
        if (!recount) continue;
        const share = gap <= whole ? 1 : Math.max(FEWEST, (whole / gap) ** 1.2);
        geometry.instanceCount = Math.ceil(wood.trees.length * share);
        mesh.castShadow = gap < quality.shadowDistance;
      }
    },
  };
}

/** The trees of one kind, seen from far away, on one block of ground. */
interface Wood {
  readonly grove: Grove;
  readonly trees: readonly Standing[];
  readonly sphere: THREE.Sphere;
  /** How many of them are being drawn in detail. */
  detailed: number;
}

/** A mesh with room for some trees of one kind, and each slot's pose, (share, variant) and colour attributes. */
interface Grove {
  readonly mesh: THREE.Mesh;
  readonly geometry: THREE.InstancedBufferGeometry;
  readonly instPos: THREE.InstancedBufferAttribute;
  readonly instMeta: THREE.InstancedBufferAttribute;
  readonly instTone: THREE.InstancedBufferAttribute;
}

/** A tree: its place in its block's mesh of simple trees and, while it's close, in one of detailed trees, whose share of it is `share`. */
interface Standing extends Placed {
  readonly slot: number;
  readonly farVariant: number;
  detail: number | undefined;
  share: number;
}

/** A sphere that holds some trees, whichever way they're turned. */
function around(trees: readonly Placed[]): THREE.Sphere {
  const box = new THREE.Box3();
  for (const { at: [x, y, z, height, width] } of trees) {
    // Crowns can spread a little beyond their nominal width.
    box.expandByPoint(new THREE.Vector3(x - width, z - 1, -y - width)).expandByPoint(new THREE.Vector3(x + width, z + height * 1.1, -y + width));
  }
  return box.getBoundingSphere(new THREE.Sphere());
}

/** Natural June variation between individual trees without pushing into lime or blue-green. */
function tone([x, y]: Placement): THREE.Color {
  const a = (((x * 0.618 + y * 0.387) % 1) + 1) % 1;
  const b = (((x * 0.293 + y * 0.719) % 1) + 1) % 1;
  const bright = 0.88 + 0.22 * a;
  return new THREE.Color(bright * (0.95 + 0.10 * b), bright * (0.98 + 0.05 * b), bright * (0.96 - 0.08 * b));
}

/**
 * Trees by the kind they look like from far away and the square block of ground they're on, so that blocks out of view can be
 * skipped. Within a block they're in no particular order, so that the first few are spread all over it.
 */
function blocks(plan: Plan): Map<string, Placed[]> {
  const found = new Map<string, Placed[]>();
  for (const kind of Object.keys(KINDS) as Kind[]) {
    for (const at of plan[kind]) {
      const key = `${KINDS[kind]} ${Math.floor(at[0] / BLOCK)},${Math.floor(at[1] / BLOCK)}`;
      const block = found.get(key);
      if (block) block.push({ kind, at });
      else found.set(key, [{ kind, at }]);
    }
  }
  const scattered = ({ at: [x, y] }: Placed) => Math.abs(Math.sin(x * 127.1 + y * 311.7) * 43758.5453) % 1;
  for (const block of found.values()) block.sort((a, b) => scattered(a) - scattered(b));
  return found;
}
