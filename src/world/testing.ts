/** Loads the whole built world from disk, for tests. */
import { readFileSync } from 'node:fs';
import { Places } from '../people/places';
import { Ground, type TileFacts, tileName, type WorldMeta } from './ground';

const ASSETS = new URL('../../public/assets/', import.meta.url);
export const read = (file: string) => readFileSync(new URL(file, ASSETS));
export const json = <T>(file: string) => JSON.parse(read(file).toString()) as T;

export const meta = json<WorldMeta>('world/world.json');
export const ground = new Ground(meta);
export const places = new Places();
for (const at of meta.tiles) {
  const name = tileName(at);
  const facts = json<TileFacts>(`world/${name}.json`);
  const bytes = read(`world/${name}.bin`);
  ground.add(at, facts, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) as ArrayBuffer);
  places.add(name, facts.people);
}
