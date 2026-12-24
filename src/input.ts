import type { Controls } from './car/vehicle';

const KEYS: Record<string, 'left' | 'right' | 'throttle' | 'brake' | 'handbrake'> = {
  ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', ArrowUp: 'throttle', KeyW: 'throttle',
  ArrowDown: 'brake', KeyS: 'brake', Space: 'handbrake',
};
const DEAD_ZONE = 0.08;

/** Keyboard and gamepad driving controls. Key presses ramp up and down, so the car isn't all or nothing. */
export class Input {
  private readonly held = new Set<string>();
  private readonly state: Controls = { throttle: 0, brake: 0, steer: 0, handbrake: false };
  onReset: () => void = () => {};

  constructor() {
    window.addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const action = KEYS[e.code];
      if (action) {
        this.held.add(action);
        e.preventDefault();
      } else if (e.code === 'KeyR' && !e.repeat) this.onReset();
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

    const pad = navigator.getGamepads().find((p) => p?.mapping === 'standard');
    if (!pad) return s;
    const axis = pad.axes[0] ?? 0;
    const steer = Math.abs(axis) < DEAD_ZONE ? 0 : -Math.sign(axis) * ((Math.abs(axis) - DEAD_ZONE) / (1 - DEAD_ZONE)) ** 1.6;
    return {
      throttle: Math.max(s.throttle, pad.buttons[7]?.value ?? 0),
      brake: Math.max(s.brake, pad.buttons[6]?.value ?? 0),
      steer: steer || s.steer,
      handbrake: s.handbrake || (pad.buttons[0]?.pressed ?? false),
    };
  }
}
