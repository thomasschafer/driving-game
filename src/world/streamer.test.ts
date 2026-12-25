import { describe, expect, it, vi } from 'vitest';
import { type TileAt, tileName, type WorldMeta } from './ground';
import { Streamer, type TilePart } from './streamer';

const meta = { tile: 100, tiles: Array.from({ length: 100 }, (_, k): TileAt => [k % 10, Math.floor(k / 10)]) } as unknown as WorldMeta;
const settle = async () => {
  for (let i = 0; i < 200; i++) await Promise.resolve();
};

function world(failures = 0) {
  const log: string[] = [];
  const errors: unknown[] = [];
  let left = failures;
  const there = new Set<string>();
  const part = (name: string, within: number, after?: string): TilePart => ({
    name, within, ...(after === undefined ? {} : { after }),
    async load(at) {
      await Promise.resolve();
      if (left > 0) {
        left--;
        throw new Error('no connection');
      }
      const key = `${name} ${tileName(at)}`;
      expect(there.has(key)).toBe(false);
      if (after) expect(there.has(`${after} ${tileName(at)}`)).toBe(true);
      there.add(key);
      log.push(key);
    },
    unload(at) {
      expect(there.delete(`${name} ${tileName(at)}`)).toBe(true);
      if (name === 'ground') expect(there.has(`street ${tileName(at)}`)).toBe(false);
    },
  });
  return { log, there, errors, streamer: new Streamer(meta, [part('ground', 150), part('street', 60, 'ground')], (error) => errors.push(error)) };
}

describe('streaming the world', () => {
  it('loads what is near, nearest first, and each part after what it needs', async () => {
    const { log, there, streamer } = world();
    streamer.update(550, 550);
    expect(streamer.ready('ground', 550, 550, 0)).toBe(false);
    await settle();
    expect(log[0]).toBe('ground 5_5');
    expect(streamer.ready('ground', 550, 550, 150)).toBe(true);
    expect(streamer.ready('street', 550, 550, 60)).toBe(true);
    expect(streamer.ready('street', 550, 550, 150)).toBe(false);
    // The street's 60 m reach the four tiles beside this one. The ground's 150 m also reach those at the corners, and the next four straight on.
    expect([...there].filter((k) => k.startsWith('street'))).toHaveLength(5);
    expect([...there].filter((k) => k.startsWith('ground'))).toHaveLength(13);
  });

  it('lets go of what is left behind, but not at once', async () => {
    const { there, streamer } = world();
    streamer.update(550, 550);
    await settle();
    streamer.update(610, 550);
    await settle();
    expect(there.has('street 4_5')).toBe(true);
    streamer.update(950, 950);
    await settle();
    expect(there.has('street 5_5')).toBe(false);
    expect(there.has('ground 5_5')).toBe(false);
    expect(streamer.ready('street', 950, 950, 60)).toBe(true);
  });

  it('reports what cannot be loaded, and tries again later', async () => {
    vi.useFakeTimers();
    const { streamer, errors } = world(5);
    streamer.update(550, 550);
    for (let i = 0; i < 6; i++) {
      await settle();
      vi.advanceTimersByTime(10_000);
    }
    await settle();
    vi.useRealTimers();
    expect(errors).toHaveLength(5);
    expect(streamer.ready('street', 550, 550, 60)).toBe(true);
  });
});
