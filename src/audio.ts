import type { Vehicle } from './car/vehicle';

/** Electric car sounds, synthesised: motor whine, tyre roar, wind, tyre squeal and bumps. */
export class CarAudio {
  private context: AudioContext | undefined;
  private motor!: { osc: OscillatorNode; gain: GainNode; ratio: number }[];
  private road!: GainNode;
  private roadTone!: BiquadFilterNode;
  private wind!: GainNode;
  private squeal!: GainNode;
  private noise!: AudioBuffer;

  constructor() {
    // Browsers only allow sound after the player does something.
    const begin = () => {
      if (!this.context) this.build();
    };
    addEventListener('keydown', begin, { once: true });
    addEventListener('pointerdown', begin, { once: true });
  }

  update(vehicle: Vehicle, throttle: number): void {
    const { context } = this;
    if (!context) return;
    const now = context.currentTime;
    const v = Math.abs(vehicle.forward);
    const set = (param: AudioParam, value: number) => param.setTargetAtTime(value, now, 0.06);
    for (const { osc, gain, ratio } of this.motor) {
      set(osc.frequency, 40 + v * 21 * ratio);
      set(gain.gain, (Math.min(v / 5, 1) * (0.004 + throttle * 0.011)) / ratio ** 0.6);
    }
    set(this.road.gain, Math.min(v / 28, 1) ** 1.3 * 0.24);
    set(this.roadTone.frequency, 170 + v * 17);
    set(this.wind.gain, Math.min(v / 45, 1) ** 2 * 0.12);
    set(this.squeal.gain, Math.min(Math.max(...vehicle.wheels.map((w) => w.slip)) * 0.9, 0.16));
    if (vehicle.impact > 0.6) this.thump(Math.min(vehicle.impact / 9, 1));
    vehicle.impact = 0;
  }

  private build(): void {
    const context = new AudioContext();
    this.context = context;
    const master = context.createDynamicsCompressor();
    master.connect(context.destination);
    this.noise = context.createBuffer(1, context.sampleRate * 3, context.sampleRate);
    const samples = this.noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    const hiss = (type: BiquadFilterType, frequency: number, q: number) => {
      const source = context.createBufferSource();
      const filter = context.createBiquadFilter();
      const gain = context.createGain();
      source.buffer = this.noise;
      source.loop = true;
      filter.type = type;
      filter.frequency.value = frequency;
      filter.Q.value = q;
      gain.gain.value = 0;
      source.connect(filter).connect(gain).connect(master);
      source.start();
      return { filter, gain };
    };
    const road = hiss('lowpass', 200, 0.6);
    this.road = road.gain;
    this.roadTone = road.filter;
    this.wind = hiss('bandpass', 900, 0.5).gain;
    this.squeal = hiss('bandpass', 1150, 14).gain;
    this.motor = [1, 2.02, 5.9].map((ratio) => {
      const osc = context.createOscillator();
      const gain = context.createGain();
      osc.type = 'sine';
      gain.gain.value = 0;
      osc.connect(gain).connect(master);
      osc.start();
      return { osc, gain, ratio };
    });
  }

  private thump(strength: number): void {
    const context = this.context!;
    const source = context.createBufferSource();
    const filter = context.createBiquadFilter();
    const gain = context.createGain();
    source.buffer = this.noise;
    filter.type = 'lowpass';
    filter.frequency.value = 260 + strength * 700;
    gain.gain.setValueAtTime(strength * 0.7, context.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, context.currentTime + 0.22);
    source.connect(filter).connect(gain).connect(context.destination);
    source.start(0, Math.random() * 2, 0.25);
  }
}
