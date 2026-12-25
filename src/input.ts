import type { Controls } from './car/vehicle';

const KEYS: Record<string, 'left' | 'right' | 'throttle' | 'brake' | 'handbrake'> = {
  ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', ArrowUp: 'throttle', KeyW: 'throttle',
  ArrowDown: 'brake', KeyS: 'brake', Space: 'handbrake',
};
const DEAD_ZONE = 0.08;
/** Worn triggers don't rest at zero. */
const TRIGGER_DEAD_ZONE = 0.05;

/** The first ordinary gamepad, if the browser has one and lets the page see it. */
function gamepad(): Gamepad | undefined {
  try {
    return navigator.getGamepads?.().find((p) => p?.mapping === 'standard') ?? undefined;
  } catch {
    // A page embedded without permission for gamepads.
    return undefined;
  }
}

/** A reading between -1 and 1, or 0 if it's missing or broken. */
function reading(value: number | undefined): number {
  return value !== undefined && Number.isFinite(value) ? Math.max(-1, Math.min(1, value)) : 0;
}

function trigger(value: number | undefined): number {
  return Math.max(0, (reading(value) - TRIGGER_DEAD_ZONE) / (1 - TRIGGER_DEAD_ZONE));
}

/** Keyboard and gamepad driving controls. Key presses ramp up and down, so the car isn't all or nothing. */
export class Input {
  private readonly held = new Set<string>();
  private readonly state: Controls = { throttle: 0, brake: 0, steer: 0, handbrake: false };
  onReset: () => void = () => {};
  onMap: () => void = () => {};

  constructor() {
    window.addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const action = KEYS[e.code];
      if (action) {
        this.held.add(action);
        e.preventDefault();
      } else if (e.code === 'KeyR' && !e.repeat) this.onReset();
      else if (e.code === 'KeyM' && !e.repeat) this.onMap();
    });
    window.addEventListener('keyup', (e) => this.held.delete(KEYS[e.code] ?? ''));
    window.addEventListener('blur', () => this.held.clear());
  }

  read(dt: number): Controls {
    const on = (action: string) => (this.held.has(action) ? 1 : 0);
    const ramp = (now: number, target: number, up: number, down: number) => {
      const rate = (Math.abs(target) > Math.abs(now) ? up : down) * dt;
      return now + Math.max(-rate, Math.min(rate, target - now));
    };
    const s = this.state;
    s.throttle = ramp(s.throttle, on('throttle'), 2.2, 6);
    s.brake = ramp(s.brake, on('brake'), 3, 8);
    s.steer = ramp(s.steer, on('left') - on('right'), 2.6, 4);
    s.handbrake = on('handbrake') === 1;

    const pad = gamepad();
    if (!pad) return s;
    const axis = reading(pad.axes[0]);
    const steer = Math.abs(axis) < DEAD_ZONE ? 0 : -Math.sign(axis) * ((Math.abs(axis) - DEAD_ZONE) / (1 - DEAD_ZONE)) ** 1.6;
    return {
      throttle: Math.max(s.throttle, trigger(pad.buttons[7]?.value)),
      brake: Math.max(s.brake, trigger(pad.buttons[6]?.value)),
      steer: steer || s.steer,
      handbrake: s.handbrake || (pad.buttons[0]?.pressed ?? false),
    };
  }
}
