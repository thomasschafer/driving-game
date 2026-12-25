import type { Controls } from './car/vehicle';

/** Pixels of thumb travel for full lock. */
const FULL_LOCK = 85;

function find(id: string): HTMLElement {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing #${id}`);
  return found;
}

/** Every way that a touch can end, including the page losing it without a word, as when a call comes in. */
function onRelease(element: HTMLElement, lifted: (e: PointerEvent) => void, lost: () => void): void {
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) element.addEventListener(type, lifted);
  addEventListener('blur', lost);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) lost();
  });
}

/** On-screen driving: slide a thumb on the left to steer, and pedals on the right. */
export class TouchControls {
  private steer = 0;
  private throttle = 0;
  private brake = 0;

  constructor(onReset: () => void) {
    find('touch').hidden = false;
    this.steering(find('steer'), find('knob'));
    this.pedal(find('go'), (v) => (this.throttle = v));
    this.pedal(find('stop'), (v) => (this.brake = v));
    find('reset').addEventListener('click', onReset);
    const full = find('fullscreen');
    if (!document.fullscreenEnabled) full.hidden = true;
    full.addEventListener('click', () => {
      this.toggleFullscreen().catch((error: unknown) => console.info('Full screen refused:', error));
    });
    addEventListener('contextmenu', (e) => e.preventDefault());
  }

  merge(controls: Controls): Controls {
    return {
      ...controls,
      throttle: Math.max(controls.throttle, this.throttle),
      brake: Math.max(controls.brake, this.brake),
      steer: this.steer || controls.steer,
    };
  }

  private steering(area: HTMLElement, knob: HTMLElement): void {
    let pointer: number | undefined;
    let from = 0;
    area.addEventListener('pointerdown', (e) => {
      if (pointer !== undefined) return;
      pointer = e.pointerId;
      from = e.clientX;
      area.setPointerCapture(e.pointerId);
    });
    area.addEventListener('pointermove', (e) => {
      if (e.pointerId !== pointer) return;
      const x = Math.max(-1, Math.min(1, (e.clientX - from) / FULL_LOCK));
      // Finer control near the centre.
      this.steer = -Math.sign(x) * Math.abs(x) ** 1.4;
      knob.style.transform = `translateX(${x * 56}px)`;
    });
    const letGo = () => {
      pointer = undefined;
      this.steer = 0;
      knob.style.transform = '';
    };
    onRelease(area, (e) => {
      if (e.pointerId === pointer) letGo();
    }, letGo);
  }

  private pedal(button: HTMLElement, set: (value: number) => void): void {
    button.addEventListener('pointerdown', (e) => {
      button.setPointerCapture(e.pointerId);
      button.classList.add('down');
      set(1);
    });
    const end = () => {
      button.classList.remove('down');
      set(0);
    };
    onRelease(button, end, end);
  }

  private async toggleFullscreen(): Promise<void> {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
      return;
    }
    await document.documentElement.requestFullscreen({ navigationUI: 'hide' });
    const orientation = screen.orientation as ScreenOrientation & { lock?: (to: string) => Promise<void> };
    // Not every device can lock its rotation, and the game works either way up.
    await orientation.lock?.('landscape').catch((error: unknown) => console.info('Rotation not locked:', error));
  }
}
