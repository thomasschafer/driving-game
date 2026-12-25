import * as THREE from 'three/webgpu';
import {
  attribute, cameraViewMatrix, cos, float, Fn, int, ivec2, mix, mx_noise_float,
  pmremTexture, positionPrevious, positionWorld, sin, step, textureLoad, varying, vec3, vertexIndex,
} from 'three/tsl';
import type { Assets } from '../assets';
import type { Quality } from '../quality';
import type { LodSpec, PeopleData, Person } from './types';

const INDEX_ROW_WIDTH = 2048;

interface LodBuffers {
  readonly indexTex: THREE.DataTexture;
  readonly attrColTex: THREE.DataTexture;
  readonly attrMatTex: THREE.DataTexture;
  readonly posVatTex: THREE.DataTexture;
  readonly nrmVatTex: THREE.DataTexture;
  readonly indexRowsPerChar: number;
}

interface LodLayer {
  readonly mesh: THREE.InstancedMesh;
  readonly pose: THREE.InstancedBufferAttribute;
  readonly prevPose: THREE.InstancedBufferAttribute;
  readonly anim: THREE.InstancedBufferAttribute;
  readonly top: THREE.InstancedBufferAttribute;
  readonly bottom: THREE.InstancedBufferAttribute;
  readonly outer: THREE.InstancedBufferAttribute;
  readonly accent: THREE.InstancedBufferAttribute;
  readonly slots: (number | undefined)[];
  readonly capacity: number;
  readonly tris: number;
}

/**
 * Draws every pedestrian across all 8 distinct character models in just 2 draw calls (1 near, 1 far)
 * using an indirect-indexed vertex animation texture (VAT) and per-instance muted clothing colours.
 */
export class PeopleRenderer {
  readonly root = new THREE.Group();
  private readonly near: LodLayer;
  private readonly far: LodLayer;
  private readonly nearSlotOf = new Map<number, number>();
  private readonly farSlotOf = new Map<number, number>();
  private readonly detailRange: number;
  private readonly maxNear: number;
  private readonly dummyMatrix = new THREE.Matrix4();

  private constructor(
    data: PeopleData,
    nearBuf: LodBuffers,
    farBuf: LodBuffers,
    quality: Quality,
    surroundings: THREE.Texture,
  ) {
    this.detailRange = quality.peopleDetailRange;
    this.maxNear = quality.peopleNear;
    this.near = createLodLayer(data, data.near, nearBuf, quality.peopleNear, surroundings);
    this.far = createLodLayer(data, data.far, farBuf, quality.people, surroundings);
    this.root.add(this.near.mesh, this.far.mesh);
  }

  static async load(
    assets: Assets,
    data: PeopleData,
    quality: Quality,
    surroundings: THREE.Texture,
  ): Promise<PeopleRenderer> {
    const [vatCompressed, glb] = await Promise.all([
      assets.bytes('people-vat.bin'),
      assets.model('people.glb'),
    ]);
    // Verify GLB contains all 8 near & far character meshes (also keeps loading progress at 100%).
    let glbMeshes = 0;
    glb.scene.traverse((o) => {
      if (o instanceof THREE.Mesh) glbMeshes++;
    });
    if (glbMeshes < data.characters.length * 2) {
      throw new Error(`people.glb has ${glbMeshes} meshes, expected ${data.characters.length * 2}`);
    }
    const raw = await gunzip(vatCompressed);
    const { near, far } = unpackVat(raw, data);
    return new PeopleRenderer(data, near, far, quality, surroundings);
  }

  /** Update near and far instanced buffers from current simulation state. */
  update(people: readonly Person[], camera: THREE.Vector3): void {
    // Sort by distance so the closest pedestrians always get the detailed near model up to `maxNear`.
    const ranked = people.map((p) => {
      const dx = p.x - camera.x;
      const dz = -p.y - camera.z;
      return { p, dist: Math.hypot(dx, dz) };
    });
    ranked.sort((a, b) => a.dist - b.dist);

    const activeNear = new Set<number>();
    const activeFar = new Set<number>();
    let nearCount = 0;

    for (const { p, dist } of ranked) {
      // Hysteresis of 2 m prevents flickering at the LOD boundary.
      const wasNear = this.nearSlotOf.has(p.id);
      const wantsNear = dist < (wasNear ? this.detailRange + 2 : this.detailRange) && nearCount < this.maxNear;
      if (wantsNear) {
        activeNear.add(p.id);
        nearCount++;
      } else {
        activeFar.add(p.id);
      }
    }

    this.syncLayer(this.near, this.nearSlotOf, ranked, activeNear);
    this.syncLayer(this.far, this.farSlotOf, ranked, activeFar);
  }

  /** Current rendered draw calls and triangles across near and far meshes (for diagnostics/budgets). */
  stats(): { readonly drawCalls: number; readonly triangles: number; readonly nearCount: number; readonly farCount: number } {
    const nearCount = this.nearSlotOf.size;
    const farCount = this.farSlotOf.size;
    return {
      drawCalls: (nearCount > 0 ? 1 : 0) + (farCount > 0 ? 1 : 0),
      triangles: nearCount * this.near.tris + farCount * this.far.tris,
      nearCount,
      farCount,
    };
  }

  private syncLayer(
    layer: LodLayer,
    slotOf: Map<number, number>,
    ranked: readonly { readonly p: Person; readonly dist: number }[],
    active: ReadonlySet<number>,
  ): void {
    // Release slots for people who left this LOD.
    for (const [id, slot] of slotOf) {
      if (!active.has(id)) {
        slotOf.delete(id);
        layer.slots[slot] = undefined;
        // Collapse freed slot to zero height below ground so it renders nothing while active slots remain above it.
        layer.pose.setXYZW(slot, 0, -1000, 0, 0);
        layer.prevPose.setXYZW(slot, 0, -1000, 0, 0);
        layer.anim.setXYZW(slot, 0, 0, 0, 0);
      }
    }

    for (const { p } of ranked) {
      if (!active.has(p.id)) continue;
      let slot = slotOf.get(p.id);
      const isNew = slot === undefined;
      if (slot === undefined) {
        slot = layer.slots.indexOf(undefined);
        if (slot < 0) slot = layer.slots.length;
        if (slot >= layer.capacity) continue;
        layer.slots[slot] = p.id;
        slotOf.set(p.id, slot);
        // Set outfit attributes once when entering this slot.
        const { top, bottom, outer, shoes, skinShift } = p.outfit;
        layer.top.setXYZ(slot, top[0], top[1], top[2]);
        layer.bottom.setXYZ(slot, bottom[0], bottom[1], bottom[2]);
        layer.outer.setXYZ(slot, outer[0], outer[1], outer[2]);
        layer.accent.setXYZW(slot, shoes[0], shoes[1], shoes[2], skinShift);
      }
      // World physics (x east, y north, z up, heading anticlockwise from east) -> Three.js (x, z, -y, yaw = heading + PI/2).
      const yaw = p.heading + Math.PI / 2;
      const prevYaw = (isNew ? p.heading : p.prevHeading) + Math.PI / 2;
      layer.pose.setXYZW(slot, p.x, p.z, -p.y, yaw);
      layer.prevPose.setXYZW(slot, isNew ? p.x : p.prevX, isNew ? p.z : p.prevZ, -(isNew ? p.y : p.prevY), prevYaw);
      layer.anim.setXYZW(slot, p.character, p.walkPhase, p.idlePhase, p.walkWeight);
      layer.mesh.setMatrixAt(slot, this.dummyMatrix);
    }

    while (layer.slots.length > 0 && layer.slots[layer.slots.length - 1] === undefined) {
      layer.slots.pop();
    }
    layer.mesh.count = layer.slots.length;
    layer.mesh.visible = layer.slots.length > 0;
    layer.pose.needsUpdate = true;
    layer.prevPose.needsUpdate = true;
    layer.anim.needsUpdate = true;
    layer.top.needsUpdate = true;
    layer.bottom.needsUpdate = true;
    layer.outer.needsUpdate = true;
    layer.accent.needsUpdate = true;
    layer.mesh.instanceMatrix.needsUpdate = true;
  }
}

function createLodLayer(
  data: PeopleData,
  lod: LodSpec,
  buf: LodBuffers,
  capacity: number,
  surroundings: THREE.Texture,
): LodLayer {
  const vertexCount = lod.tris * 3;
  const geometry = new THREE.BufferGeometry();
  // Non-indexed dummy position attribute supplies the exact draw vertex count (3 * tris).
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vertexCount * 3), 3));

  const pose = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
  const prevPose = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
  const anim = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
  const top = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
  const bottom = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
  const outer = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
  const accent = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
  geometry.setAttribute('instPose', pose);
  geometry.setAttribute('instPrevPose', prevPose);
  geometry.setAttribute('instAnim', anim);
  geometry.setAttribute('instTop', top);
  geometry.setAttribute('instBottom', bottom);
  geometry.setAttribute('instOuter', outer);
  geometry.setAttribute('instAccent', accent);

  const material = createVatMaterial(data, buf, surroundings);
  const mesh = new THREE.InstancedMesh(geometry, material, capacity);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  mesh.count = 0;
  mesh.visible = false;
  const identity = new THREE.Matrix4();
  for (let i = 0; i < capacity; i++) mesh.setMatrixAt(i, identity);
  mesh.instanceMatrix.needsUpdate = true;

  return { mesh, pose, prevPose, anim, top, bottom, outer, accent, slots: [], capacity, tris: lod.tris };
}

function createVatMaterial(data: PeopleData, buf: LodBuffers, surroundings: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const instPose = attribute<'vec4'>('instPose', 'vec4');
  const instPrevPose = attribute<'vec4'>('instPrevPose', 'vec4');
  const instAnim = attribute<'vec4'>('instAnim', 'vec4');
  const instTop = attribute<'vec3'>('instTop', 'vec3');
  const instBottom = attribute<'vec3'>('instBottom', 'vec3');
  const instOuter = attribute<'vec3'>('instOuter', 'vec3');
  const instAccent = attribute<'vec4'>('instAccent', 'vec4');

  const charIdx = instAnim.x.add(0.5).toInt();
  const walkFrames = data.walkFrames;
  const idleFrames = data.idleFrames;
  const totalFrames = data.totalFrames;

  // Resolve this triangle corner's vertex index for the instance's character.
  const idxX = vertexIndex.toInt().mod(int(INDEX_ROW_WIDTH));
  const idxY = charIdx.mul(int(buf.indexRowsPerChar)).add(vertexIndex.toInt().div(int(INDEX_ROW_WIDTH)));
  const idxTexel = textureLoad(buf.indexTex, ivec2(idxX, idxY));
  const vIdx = idxTexel.r.mul(255).add(0.5).toInt().add(idxTexel.g.mul(255).add(0.5).toInt().mul(256));

  // Walk cycle frame indices + fractional blend (wrapping seamlessly across WALK_FRAMES).
  const wPosF = instAnim.y.fract().mul(walkFrames);
  const wf0 = wPosF.floor().toInt().mod(int(walkFrames));
  const wf1 = wf0.add(1).mod(int(walkFrames));
  const wFrac = wPosF.fract();

  // Idle stand frame indices + fractional blend.
  const iPosF = instAnim.z.fract().mul(idleFrames);
  const if0 = iPosF.floor().toInt().mod(int(idleFrames)).add(int(walkFrames));
  const if1 = iPosF.floor().toInt().add(1).mod(int(idleFrames)).add(int(walkFrames));
  const iFrac = iPosF.fract();

  const rowBase = charIdx.mul(int(totalFrames));
  const walkWeight = instAnim.w.clamp(0, 1);

  const samplePos = (frameIdx: THREE.Node<'int'>) => textureLoad(buf.posVatTex, ivec2(vIdx, rowBase.add(frameIdx))).xyz;
  const sampleNrm = (frameIdx: THREE.Node<'int'>) => textureLoad(buf.nrmVatTex, ivec2(vIdx, rowBase.add(frameIdx))).xyz.mul(2).sub(1);

  const localPos = Fn(() => {
    const pWalk = mix(samplePos(wf0), samplePos(wf1), wFrac);
    const pIdle = mix(samplePos(if0), samplePos(if1), iFrac);
    return mix(pIdle, pWalk, walkWeight);
  })();

  const localNrm = Fn(() => {
    const nWalk = mix(sampleNrm(wf0), sampleNrm(wf1), wFrac);
    const nIdle = mix(sampleNrm(if0), sampleNrm(if1), iFrac);
    return mix(nIdle, nWalk, walkWeight).normalize();
  })();

  const yaw = instPose.w;
  const cy = cos(yaw);
  const sy = sin(yaw);
  const rotateY = (v: THREE.Node<'vec3'>, c: THREE.Node<'float'>, s: THREE.Node<'float'>) =>
    vec3(v.x.mul(c).add(v.z.mul(s)), v.y, v.z.mul(c).sub(v.x.mul(s)));

  const worldPos = rotateY(localPos, cy, sy).add(instPose.xyz);
  const prevWorldPos = rotateY(localPos, cos(instPrevPose.w), sin(instPrevPose.w)).add(instPrevPose.xyz);
  const worldNrm = rotateY(localNrm, cy, sy);

  // Pass vertex-fetched attributes cleanly across to the fragment stage.
  const vNormal = varying(worldNrm, 'vPersonNormal');
  const vCol = varying(textureLoad(buf.attrColTex, ivec2(vIdx, charIdx)), 'vPersonCol');
  const vMat = varying(textureLoad(buf.attrMatTex, ivec2(vIdx, charIdx)), 'vPersonMat');
  const vLocalY = varying(localPos.y, 'vPersonY');
  const vTop = varying(instTop, 'vPersonTop');
  const vBottom = varying(instBottom, 'vPersonBottom');
  const vOuter = varying(instOuter, 'vPersonOuter');
  const vAccent = varying(instAccent, 'vPersonAccent');

  const material = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  // Supply exact previous-frame vertex position so TRAA and motion blur stay razor sharp on pedestrians.
  material.positionNode = Fn(() => {
    positionPrevious.assign(prevWorldPos);
    return worldPos;
  })();
  material.castShadowPositionNode = worldPos;
  material.normalNode = vNormal.normalize().transformDirection(cameraViewMatrix);
  // Match the baked ambient irradiance level of the street so sunlit figures never wash out.
  material.envNode = pmremTexture(surroundings).mul(0.32);
  material.shadowSide = THREE.DoubleSide;

  // Fragment shading: decode region ID and tint clothing per instance, keeping skin & hair natural.
  const region = vMat.x.mul(255).add(0.5).floor();
  const isRegion = (id: number) => step(region.sub(id).abs(), 0.4);
  const isSkin = isRegion(0);
  const isTop = isRegion(2);
  const isBottom = isRegion(3);
  const isJacket = isRegion(4);
  const isShoes = isRegion(5);
  const isBag = isRegion(6);
  const isCloth = isTop.add(isBottom).add(isJacket).min(1);

  const baseLinear = vCol.rgb.mul(vCol.rgb);
  // Subtle fabric weave micro-variation so clothes never look flat or plastic.
  const weave = mx_noise_float(positionWorld.mul(44)).mul(0.055).add(1.0);
  // Natural matte skin tone with gentle per-instance warmth/melanin variation.
  const skinCol = baseLinear.mul(vec3(float(0.78).add(vAccent.w), float(0.75).add(vAccent.w.mul(0.85)), float(0.72).add(vAccent.w.mul(0.7))));

  let tinted: THREE.Node<'vec3'> = baseLinear;
  tinted = mix(tinted, skinCol, isSkin);
  tinted = mix(tinted, baseLinear.mul(vTop).mul(weave), isTop);
  tinted = mix(tinted, baseLinear.mul(vBottom).mul(weave), isBottom);
  tinted = mix(tinted, baseLinear.mul(vOuter).mul(weave), isJacket);
  tinted = mix(tinted, baseLinear.mul(vAccent.rgb), isShoes);
  tinted = mix(tinted, baseLinear.mul(vOuter.mul(0.82)), isBag);

  material.colorNode = tinted;
  // Cloth is matte (~0.90), skin matte-satin (~0.66), hair (~0.58), leather/shoes (~0.55).
  material.roughnessNode = mix(vMat.y.clamp(0.18, 0.96), float(0.90), isCloth);
  // Subtle ground-contact darkening right under the shoes so figures feel anchored to the pavers.
  const contactAo = vLocalY.smoothstep(0.0, 0.14).mul(0.24).add(0.76);
  material.aoNode = vCol.a.mul(contactAo);
  // Tiny warm subsurface lift on skin only so faces in street shade stay lifelike instead of grey clay.
  material.emissiveNode = skinCol.mul(vec3(0.014, 0.008, 0.005)).mul(isSkin);

  return material;
}

async function gunzip(compressed: ArrayBuffer): Promise<Uint8Array> {
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function unpackVat(raw: Uint8Array, data: PeopleData): { readonly near: LodBuffers; readonly far: LodBuffers } {
  const C = data.characters.length;
  const F = data.totalFrames;
  const [minX, minY, minZ] = data.posMin;
  const [spanX, spanY, spanZ] = data.posSpan;
  let offset = 0;

  const readLod = (lod: LodSpec): LodBuffers => {
    const T3 = lod.tris * 3;
    const V = lod.maxVerts;

    // 1. Triangle indices uint16[C, T*3] -> packed into RG8 texture of width INDEX_ROW_WIDTH.
    const idxBytes = C * T3 * 2;
    const idxView = new DataView(raw.buffer, raw.byteOffset + offset, idxBytes);
    offset += idxBytes;
    const rowsPerChar = Math.ceil(T3 / INDEX_ROW_WIDTH);
    const idxTexData = new Uint8Array(INDEX_ROW_WIDTH * C * rowsPerChar * 2);
    for (let c = 0; c < C; c++) {
      const dstBase = c * rowsPerChar * INDEX_ROW_WIDTH * 2;
      for (let i = 0; i < T3; i++) {
        const v = idxView.getUint16((c * T3 + i) * 2, true);
        idxTexData[dstBase + i * 2] = v & 0xff;
        idxTexData[dstBase + i * 2 + 1] = (v >> 8) & 0xff;
      }
    }
    const indexTex = makeDataTex(idxTexData, INDEX_ROW_WIDTH, C * rowsPerChar, THREE.RGFormat, THREE.UnsignedByteType);

    // 2. Vertex colours + AO uint8[C, V, 4]
    const colLen = C * V * 4;
    const colData = raw.slice(offset, offset + colLen);
    offset += colLen;
    const attrColTex = makeDataTex(colData, V, C, THREE.RGBAFormat, THREE.UnsignedByteType);

    // 3. Vertex region + roughness uint8[C, V, 4]
    const matData = raw.slice(offset, offset + colLen);
    offset += colLen;
    const attrMatTex = makeDataTex(matData, V, C, THREE.RGBAFormat, THREE.UnsignedByteType);

    // 4. Frame-delta 16-bit quantised positions -> decode to RGBA16F DataTexture (x, y, z, 1) in metres.
    const posPlaneLen = C * F * V * 3;
    const posHi = raw.subarray(offset, offset + posPlaneLen);
    offset += posPlaneLen;
    const posLo = raw.subarray(offset, offset + posPlaneLen);
    offset += posPlaneLen;

    const posHalf = new Uint16Array(C * F * V * 4);
    const oneHalf = THREE.DataUtils.toHalfFloat(1);
    const acc = new Uint16Array(V * 3);
    const inv65535 = 1 / 65535;
    for (let c = 0; c < C; c++) {
      acc.fill(0);
      for (let f = 0; f < F; f++) {
        const srcBase = (c * F + f) * V * 3;
        const dstBase = (c * F + f) * V * 4;
        for (let v = 0; v < V; v++) {
          const s = srcBase + v * 3;
          const a = v * 3;
          const qx = (acc[a]! + ((posHi[s]! << 8) | posLo[s]!)) & 0xffff;
          const qy = (acc[a + 1]! + ((posHi[s + 1]! << 8) | posLo[s + 1]!)) & 0xffff;
          const qz = (acc[a + 2]! + ((posHi[s + 2]! << 8) | posLo[s + 2]!)) & 0xffff;
          acc[a] = qx;
          acc[a + 1] = qy;
          acc[a + 2] = qz;
          const d = dstBase + v * 4;
          posHalf[d] = THREE.DataUtils.toHalfFloat(minX + qx * inv65535 * spanX);
          posHalf[d + 1] = THREE.DataUtils.toHalfFloat(minY + qy * inv65535 * spanY);
          posHalf[d + 2] = THREE.DataUtils.toHalfFloat(minZ + qz * inv65535 * spanZ);
          posHalf[d + 3] = oneHalf;
        }
      }
    }
    const posVatTex = makeDataTex(posHalf, V, C * F, THREE.RGBAFormat, THREE.HalfFloatType);

    // 5. Frame-delta 8-bit normals -> decode to RGBA8 DataTexture.
    const nrmDelta = raw.subarray(offset, offset + posPlaneLen);
    offset += posPlaneLen;
    const nrmRgba = new Uint8Array(C * F * V * 4);
    const nAcc = new Uint8Array(V * 3);
    for (let c = 0; c < C; c++) {
      nAcc.fill(0);
      for (let f = 0; f < F; f++) {
        const srcBase = (c * F + f) * V * 3;
        const dstBase = (c * F + f) * V * 4;
        for (let v = 0; v < V; v++) {
          const s = srcBase + v * 3;
          const a = v * 3;
          const nx = (nAcc[a]! + nrmDelta[s]!) & 0xff;
          const ny = (nAcc[a + 1]! + nrmDelta[s + 1]!) & 0xff;
          const nz = (nAcc[a + 2]! + nrmDelta[s + 2]!) & 0xff;
          nAcc[a] = nx;
          nAcc[a + 1] = ny;
          nAcc[a + 2] = nz;
          const d = dstBase + v * 4;
          nrmRgba[d] = nx;
          nrmRgba[d + 1] = ny;
          nrmRgba[d + 2] = nz;
          nrmRgba[d + 3] = 255;
        }
      }
    }
    const nrmVatTex = makeDataTex(nrmRgba, V, C * F, THREE.RGBAFormat, THREE.UnsignedByteType);

    return { indexTex, attrColTex, attrMatTex, posVatTex, nrmVatTex, indexRowsPerChar: rowsPerChar };
  };

  const near = readLod(data.near);
  const far = readLod(data.far);
  if (offset !== raw.byteLength) {
    throw new Error(`Unexpected people-vat.bin size: read ${offset} of ${raw.byteLength} bytes`);
  }
  return { near, far };
}

function makeDataTex(
  data: Uint8Array | Uint16Array,
  width: number,
  height: number,
  format: THREE.PixelFormat,
  type: THREE.TextureDataType,
): THREE.DataTexture {
  const tex = new THREE.DataTexture(data, width, height, format, type);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.flipY = false;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}
