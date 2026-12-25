import * as THREE from 'three/webgpu';
import { type GLTF, GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { describe, report } from './report';

type AssetList = Readonly<Record<string, readonly [size: number, version: string]>>;
/** Every file's size and a fingerprint of its contents, from vite.config.ts, which the dev server gives out instead. */
declare const __ASSETS__: AssetList | undefined;

const AT_ONCE = 5;
MeshoptDecoder.useWorkers(2);
const ATTEMPTS = 4;
const STALLED_AFTER = 15_000;

/** Downloads the game's files a few at a time, retrying failures and reporting progress in bytes. */
export class Assets {
  private readonly received = new Map<string, number>();
  private readonly queue: (() => void)[] = [];
  private readonly gltfLoader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  private active = 0;
  /** The files that the loading bar waits for. */
  private readonly expected = new Set<string>();
  private shown = 0;

  static async open(base: string, small: boolean, carModel: string, onProgress: (share: number) => void): Promise<Assets> {
    const list = __ASSETS__ ?? ((await (await fetch(`${import.meta.env.BASE_URL}asset-list.json`)).json()) as AssetList);
    return new Assets(list, base, small, carModel, onProgress);
  }

  /**
   * @param small use the phone-sized textures
   * @param onProgress called with the share downloaded, 0 to 1
   */
  private constructor(private readonly list: AssetList, private readonly base: string, private readonly small: boolean, carModel: string, private readonly onProgress: (share: number) => void) {
    this.expect(Object.keys(list).filter((file) => {
      const otherCar = /^ex90.*\.glb$/.test(file) && file !== carModel;
      const otherSize = file.endsWith('.webp') && file.startsWith('textures/small/') !== small;
      const tile = /^world\/-?\d+_-?\d+\./.test(file);
      return !otherCar && !otherSize && !tile;
    }));
  }

  /** Have the loading bar wait for these files too. */
  expect(files: readonly string[]): void {
    for (const file of files) this.expected.add(file);
  }

  async json<T>(file: string): Promise<T> {
    return JSON.parse(new TextDecoder().decode(await this.bytes(file))) as T;
  }

  async model(file: string): Promise<GLTF> {
    return this.gltfLoader.parseAsync(await this.bytes(file), '');
  }

  /** A texture by name, such as "sky" or "textures/brick_red_c". */
  async texture(name: string, colour: boolean): Promise<THREE.Texture> {
    const file = `${this.small ? `textures/small/${name.split('/').at(-1)}` : name}.webp`;
    const blob = new Blob([await this.bytes(file)], { type: 'image/webp' });
    // Decoding one at a time keeps the peak memory down.
    const bitmap = await this.limited(() => createImageBitmap(blob, { imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }), `Could not decode ${file}`);
    const map = new THREE.Texture(bitmap);
    map.flipY = false;
    map.colorSpace = colour ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    map.needsUpdate = true;
    return map;
  }

  /** Several textures of the same size as one array texture. A missing one is a neutral mid grey. */
  async stack(names: readonly (string | null)[], size: number): Promise<THREE.DataArrayTexture> {
    const data = new Uint8Array(size * size * 4 * names.length).fill(200);
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Could not get a 2D canvas to stack textures');
    await Promise.all(names.map(async (name, i) => {
      if (!name) return;
      const bitmap = (await this.texture(name, false)).image as ImageBitmap;
      context.drawImage(bitmap, 0, 0, size, size);
      bitmap.close();
      data.set(context.getImageData(0, 0, size, size).data, i * size * size * 4);
    }));
    const map = new THREE.DataArrayTexture(data, size, size, names.length);
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.magFilter = THREE.LinearFilter;
    map.minFilter = THREE.LinearMipmapLinearFilter;
    map.generateMipmaps = true;
    map.needsUpdate = true;
    return map;
  }

  /** A black and white image as one byte per pixel, 1 where it's white, starting from the top left. */
  async mask(file: string): Promise<Uint8Array> {
    const bitmap = await createImageBitmap(new Blob([await this.bytes(file)], { type: 'image/png' }));
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Could not get a 2D canvas to read the kerb map');
    context.drawImage(bitmap, 0, 0);
    bitmap.close();
    const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
    const out = new Uint8Array(data.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = data[i * 4]! > 127 ? 1 : 0;
    return out;
  }

  bytes(file: string): Promise<ArrayBuffer> {
    return this.limited(async () => {
      for (let attempt = 1; ; attempt++) {
        try {
          return await this.download(file);
        } catch (error) {
          this.progress(file, 0);
          report(`attempt ${attempt} at ${file} failed: ${describe(error)}`);
          if (attempt === ATTEMPTS) throw error;
          await new Promise((resolve) => setTimeout(resolve, 600 * attempt));
        }
      }
    }, `Could not download ${file}`);
  }

  private async limited<T>(work: () => Promise<T>, failure: string): Promise<T> {
    if (this.active >= AT_ONCE) await new Promise<void>((resolve) => this.queue.push(resolve));
    this.active++;
    try {
      return await work();
    } catch (error) {
      throw new Error(`${failure}: ${describe(error)}`, { cause: error });
    } finally {
      this.active--;
      this.queue.shift()?.();
    }
  }

  private async download(file: string): Promise<ArrayBuffer> {
    // A connection can go quiet without closing, as when a phone changes network.
    const stalled = new AbortController();
    let timer = 0;
    const wait = () => {
      clearTimeout(timer);
      timer = window.setTimeout(() => stalled.abort(new Error('the connection stalled')), STALLED_AFTER);
    };
    wait();
    const known = this.list[file];
    if (!known) throw new Error('no such file in this build');
    const response = await fetch(`${this.base}/${file}?version=${known[1]}`, { signal: stalled.signal });
    if (response.status === 410) throw new Error('the game has been updated since this page loaded');
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    if (!response.body) throw new Error('empty response');
    const chunks: Uint8Array<ArrayBuffer>[] = [];
    let size = 0;
    const reader = response.body.getReader();
    for (let part = await reader.read(); !part.done; part = await reader.read()) {
      chunks.push(part.value);
      size += part.value.length;
      wait();
      this.progress(file, size);
    }
    clearTimeout(timer);
    return new Blob(chunks).arrayBuffer();
  }

  private progress(file: string, bytes: number): void {
    this.received.set(file, bytes);
    let [sum, total] = [0, 0];
    for (const name of this.expected) {
      sum += this.received.get(name) ?? 0;
      total += this.list[name]?.[0] ?? 0;
    }
    // It never goes back, though a retry or finding more to wait for would have it do so.
    this.shown = Math.max(this.shown, Math.min(sum / Math.max(total, 1), 1));
    this.onProgress(this.shown);
  }
}
