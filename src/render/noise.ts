import * as THREE from 'three/webgpu';
import { texture, vec2 } from 'three/tsl';

const SIZE = 512;
/** Units that the texture covers before it repeats, so that the coarsest noise has features one unit across. */
const UNITS = 16;
/** The spread that each channel is scaled to, which is that of three.js's own `mx_noise_float`. */
const SPREAD = 0.28;

/** Gradient noise on a grid of `cells` that joins up with itself, or several octaves of it. */
function layer(cells: number, octaves: number, random: () => number): Float32Array {
  const out = new Float32Array(SIZE * SIZE);
  for (let octave = 0; octave < octaves; octave++) {
    const n = cells << octave;
    const step = n / SIZE;
    const turns = Float32Array.from({ length: n * n }, () => random() * 2 * Math.PI);
    const [gx, gy] = [turns.map(Math.cos), turns.map(Math.sin)];
    const ease = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
    for (let y = 0; y < SIZE; y++) {
      const v = (y + 0.5) * step;
      const [r0, fy] = [Math.floor(v), v % 1];
      const [a, b] = [r0 * n, ((r0 + 1) % n) * n];
      for (let x = 0; x < SIZE; x++) {
        const u = (x + 0.5) * step;
        const [c0, fx] = [Math.floor(u), u % 1];
        const c1 = (c0 + 1) % n;
        const dot = (at: number, dx: number, dy: number) => gx[at]! * dx + gy[at]! * dy;
        const s = ease(fx);
        const top = dot(a + c0, fx, fy) * (1 - s) + dot(a + c1, fx - 1, fy) * s;
        const bottom = dot(b + c0, fx, fy - 1) * (1 - s) + dot(b + c1, fx - 1, fy - 1) * s;
        const t = ease(fy);
        out[y * SIZE + x]! += (top * (1 - t) + bottom * t) / 2 ** octave;
      }
    }
  }
  const spread = Math.sqrt(out.reduce((sum, value) => sum + value * value, 0) / out.length);
  return out.map((value) => (value * SPREAD) / spread);
}

let made: THREE.DataTexture | undefined;

function pattern(): THREE.DataTexture {
  if (made) return made;
  let seed = 7;
  const random = () => {
    seed = (Math.imul(seed, 48271) >>> 0) % 0x7fffffff;
    return seed / 0x7fffffff;
  };
  const channels = [layer(UNITS, 1, random), layer(UNITS, 1, random), layer(UNITS, 4, random), layer(UNITS * 8, 2, random)];
  const data = new Uint8Array(SIZE * SIZE * 4);
  channels.forEach((values, c) => values.forEach((value, i) => (data[i * 4 + c] = Math.min(255, Math.max(0, Math.round(value * 127.5 + 127.5))))));
  made = new THREE.DataTexture(data, SIZE, SIZE);
  made.wrapS = made.wrapT = THREE.RepeatWrapping;
  made.magFilter = THREE.LinearFilter;
  made.minFilter = THREE.LinearMipmapLinearFilter;
  made.generateMipmaps = true;
  made.needsUpdate = true;
  return made;
}

/**
 * Four kinds of random variation from one texture lookup, each about -0.8 to 0.8: `r` and `g` are smooth, with features one unit
 * across, `b` adds three finer octaves to that, and `a` is a grain an eighth of a unit across. It evens out by itself where it
 * gets finer than a pixel, unlike noise that's worked out in the shader, and costs far less.
 */
export const noise = (at: THREE.Node<'vec2'>): THREE.Node<'vec4'> => texture(pattern(), at.div(vec2(UNITS))).mul(2).sub(1) as unknown as THREE.Node<'vec4'>;
