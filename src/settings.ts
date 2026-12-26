import { GROUP_NAMES, isTouch, type Level, LEVELS, type Levels, levelsOf, preset } from './quality';

export const CAMERAS = { low: { height: 2.2, ahead: 5 }, normal: { height: 2.95, ahead: 6 }, high: { height: 3.9, ahead: 9 } } as const;

/** What the player can choose. */
export interface Settings {
  readonly levels: Levels;
  /** Pixels drawn for each CSS pixel, across. */
  readonly resolution: number;
  /** Lower the resolution by itself while the game is slow. */
  readonly adaptive: boolean;
  readonly camera: keyof typeof CAMERAS;
  readonly showSpeed: boolean;
}

const KEY = 'settings';
/** For settings that haven't been seen to work: NEXT until the game loads with them, then STARTED until it's running well. */
const TRYING = 'settings-trying';
const [NEXT, STARTED] = ['next', 'started'];
export const [LOWEST, HIGHEST] = [0.5, 4];

/** A phone starts low, but with sharper shadows and picture than that, as a recent one can manage both. Anything else starts high. */
export function defaults(): Settings {
  return { levels: isTouch ? { ...preset('low'), shadows: 'medium' } : preset('high'), resolution: Math.min(devicePixelRatio, isTouch ? 2 : 1.5), adaptive: true, camera: 'normal', showSpeed: false };
}

/** Whatever of the saved settings still makes sense, as they may be from an older version of the game. */
export function understood(saved: unknown, otherwise: Settings): Settings {
  if (typeof saved !== 'object' || saved === null) return otherwise;
  const s = saved as Partial<Record<keyof Settings, unknown>>;
  const chosen = (typeof s.levels === 'object' && s.levels !== null ? s.levels : {}) as Partial<Record<string, unknown>>;
  const levels = Object.fromEntries(GROUP_NAMES.map((group) => {
    const level = chosen[group] as Level;
    return [group, levelsOf(group).includes(level) ? level : otherwise.levels[group]];
  })) as unknown as Levels;
  return {
    levels,
    resolution: typeof s.resolution === 'number' && s.resolution >= LOWEST && s.resolution <= HIGHEST ? s.resolution : otherwise.resolution,
    adaptive: typeof s.adaptive === 'boolean' ? s.adaptive : otherwise.adaptive,
    camera: typeof s.camera === 'string' && Object.hasOwn(CAMERAS, s.camera) ? (s.camera as Settings['camera']) : otherwise.camera,
    showSpeed: typeof s.showSpeed === 'boolean' ? s.showSpeed : otherwise.showSpeed,
  };
}

/** The settings to start with, and whether the saved ones were dropped because the game didn't get going with them last time. */
export function loadSettings(params: URLSearchParams): { settings: Settings; dropped: boolean } {
  const asked = params.get('quality');
  if (asked !== null) {
    if (!LEVELS.includes(asked as Level)) throw new Error(`Bad ?quality= value: ${asked}`);
    // For comparing and testing, so whatever the player has saved stays out of it.
    return { settings: { ...defaults(), levels: preset(asked as Level) }, dropped: false };
  }
  try {
    const trying = localStorage.getItem(TRYING);
    if (trying === NEXT) localStorage.setItem(TRYING, STARTED);
    const dropped = trying === STARTED;
    if (dropped) {
      localStorage.removeItem(KEY);
      localStorage.removeItem(TRYING);
    }
    return { settings: understood(JSON.parse(localStorage.getItem(KEY) ?? 'null'), defaults()), dropped };
  } catch (error) {
    // Private windows may have no storage.
    console.info('Settings not loaded:', error);
    return { settings: defaults(), dropped: false };
  }
}

export function saveSettings(settings: Settings, trying: boolean): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(settings));
    if (trying) localStorage.setItem(TRYING, NEXT);
  } catch (error) {
    console.info('Settings not saved:', error);
  }
}

/** The game is running well enough with these settings to change them again. */
export function settingsWork(): void {
  try {
    localStorage.removeItem(TRYING);
  } catch {
    // Without storage there was nothing to clear.
  }
}
