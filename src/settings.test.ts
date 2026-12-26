import { beforeAll, describe, expect, it, vi } from 'vitest';

type Modules = typeof import('./quality') & typeof import('./settings');
let m: Modules;
beforeAll(async () => {
  vi.stubGlobal('matchMedia', () => ({ matches: true }));
  vi.stubGlobal('devicePixelRatio', 2.6);
  m = { ...(await import('./quality')), ...(await import('./settings')) };
});

describe('settings', () => {
  it('sets the same things at every level', () => {
    const all = m.LEVELS.map((level) => Object.keys(m.qualityAt(m.preset(level))).sort());
    for (const keys of all) expect(keys).toEqual(all[0]);
  });

  it('starts a phone low', () => {
    expect(m.defaults()).toMatchObject({ levels: { ...m.preset('low'), shadows: 'medium' }, resolution: 2, adaptive: true });
  });

  it('ignores saved settings that make no sense, one by one', () => {
    const otherwise = m.defaults();
    expect(m.understood(null, otherwise)).toBe(otherwise);
    expect(m.understood('x', otherwise)).toBe(otherwise);
    const mixed = m.understood({ levels: { shadows: 'high', textures: 'enormous' }, resolution: 99, camera: 'toString', showSpeed: true }, otherwise);
    expect(mixed).toEqual({ ...otherwise, levels: { ...otherwise.levels, shadows: 'high' }, showSpeed: true });
  });

  it('tries new settings once, and drops them if the game never got going', () => {
    const kept = new Map<string, string>();
    vi.stubGlobal('localStorage', { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => kept.set(k, v), removeItem: (k: string) => kept.delete(k) });
    const none = new URLSearchParams();
    const chosen = { ...m.defaults(), levels: m.preset('ultra') };
    m.saveSettings(chosen, true);
    expect(m.loadSettings(none)).toEqual({ settings: chosen, dropped: false });
    // Loaded again without settling.
    expect(m.loadSettings(none)).toEqual({ settings: m.defaults(), dropped: true });
    m.saveSettings(chosen, true);
    m.loadSettings(none);
    m.settingsWork();
    expect(m.loadSettings(none)).toEqual({ settings: chosen, dropped: false });
  });
});
