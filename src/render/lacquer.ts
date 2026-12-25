import * as THREE from 'three/webgpu';
import { BRDF_GGX, clearcoatNormalView, clearcoatRoughness, float, positionViewDirection, vec3 } from 'three/tsl';

/** Three.js's rough highlight, which can work from the clear coat's own normal although its types don't say so. */
const haze = BRDF_GGX as unknown as (inputs: Record<string, THREE.Node>) => THREE.Node<'vec3'>;

type Direct = Parameters<THREE.LightingModel['direct']>;

/** How far across the sun is in the sky, from its middle to its edge, in radians. */
const SUN = 0.0047;
/** The share of the sun's reflection that fine scratches and dust scatter into a glow around it. */
const GLOW = 0.12;
/** The brightest that a mirrored sun is drawn. It's far past white, but dim enough that anti-aliasing copes with it. */
const BRIGHTEST = 40;
/** Reflectance of lacquer and glass seen straight on. */
const STRAIGHT_ON = 0.04;

/**
 * Mirrors the sun in the clear coat as a small sharp disc. The usual highlight for a smooth surface is a wide smear, as it can't
 * be made smooth enough. Where the surface bends within a pixel the disc spreads out and dims, which keeps creases from
 * sparkling.
 */
class Sunlit extends THREE.PhysicalLightingModel {
  override direct(data: Direct[0], builder: Direct[1]): void {
    const { lightDirection, lightColor } = data as unknown as { lightDirection: THREE.Node<'vec3'>; lightColor: THREE.Node<'vec3'> };
    const ray = positionViewDirection.negate().reflect(clearcoatNormalView);
    const spread = ray.dFdx().length().max(ray.dFdy().length());
    const radius = spread.mul(0.7).pow(2).add(SUN * SUN).sqrt();
    const seen = ray.sub(lightDirection).length().div(radius).smoothstep(0.6, 1.4).oneMinus();
    const half = lightDirection.add(positionViewDirection).normalize();
    const fresnel = positionViewDirection.dot(half).clamp().oneMinus().pow(5).mul(1 - STRAIGHT_ON).add(STRAIGHT_ON);
    const disc = fresnel.mul(seen).div(radius.mul(radius).mul(Math.PI)).mul(1 - GLOW);
    const glow = haze({ lightDirection, f0: vec3(STRAIGHT_ON), f90: float(1), roughness: clearcoatRoughness, normalView: clearcoatNormalView }).mul(clearcoatNormalView.dot(lightDirection).clamp()).mul(GLOW);
    (this.clearcoatSpecularDirect as THREE.Node<'vec3'>).addAssign(lightColor.mul(glow.add(disc)).min(BRIGHTEST));
    // The rest of the surface is lit as usual.
    this.clearcoat = false;
    super.direct(data, builder);
    this.clearcoat = true;
  }
}

/** A physical material whose clear coat, if it has one, shows the sun as it is. */
export class LacqueredMaterial extends THREE.MeshPhysicalNodeMaterial {
  override setupLightingModel(): THREE.PhysicalLightingModel {
    return this.useClearcoat ? new Sunlit(true) : super.setupLightingModel();
  }
}
