import type { Vehicle } from './car/vehicle';

/** Another car, as far as how it sounds goes. */
export interface PassingCar {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  /** Acceleration, m/s². */
  readonly a: number;
}

/** The sound of one passing car: tyres and air, and an engine under them. */
interface Voice {
  car: number | undefined;
  readonly hiss: BiquadFilterNode;
  readonly hissLevel: GainNode;
  readonly engine: OscillatorNode;
  readonly engineLevel: GainNode;
  readonly pan: StereoPannerNode;
}

const VOICES = 4;
const HEARD_TO = 60;
/** Setts are this long, in metres, and the recording of tyres crossing them has this many a second. */
const SETT = 0.2;
const SLAPS = 40;

/** The player's electric car, synthesised as motor whine, tyre roar, wind, tyre squeal and bumps, with the cars that go past and the birds about. */
export class CarAudio {
  private readonly context = new AudioContext();
  private motor!: { osc: OscillatorNode; gain: GainNode; ratio: number }[];
  private road!: GainNode;
  private roadTone!: BiquadFilterNode;
  private wind!: GainNode;
  private squeal!: GainNode;
  private setts!: { readonly source: AudioBufferSourceNode; readonly level: GainNode };
  private master!: AudioNode;
  private nextBird = 0;
  private noise!: AudioBuffer;
  private voices: Voice[] = [];
  private silenced = false;

  constructor() {
    // Opening the sound device holds everything up for a moment, so it's done while the game loads.
    this.build();
    // Browsers only allow sound after the player does something, and phones suspend it whenever the page is in the background.
    const begin = () => {
      if (this.context.state !== 'running' && !this.silenced) void this.context.resume();
    };
    addEventListener('keydown', begin);
    addEventListener('pointerdown', begin);
    addEventListener('gamepadconnected', begin);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) void this.context.suspend();
      else if (!this.silenced && navigator.userActivation.hasBeenActive) void this.context.resume();
    });
  }

  /** For good, when the game has stopped. */
  silence(): void {
    this.silenced = true;
    void this.context.suspend();
  }

  update(vehicle: Vehicle, throttle: number, others: readonly PassingCar[]): void {
    const { context } = this;
    // Its clock stands still until then, so changes would only pile up.
    if (context.state !== 'running') return;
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
    set(this.setts.source.playbackRate, Math.max(v / SETT / SLAPS, 0.05));
    set(this.setts.level.gain, vehicle.cobbled ? Math.min(v / 9, 1.3) * 0.27 : 0);
    if (now > this.nextBird) {
      this.sing(now, 1 - Math.min(v / 14, 0.85));
      this.nextBird = now + 1.5 + Math.random() * 7;
    }
    if (vehicle.impact > 0.6) this.thump(Math.min(vehicle.impact / 9, 1));
    vehicle.impact = 0;
    this.passing(vehicle, others, set);
  }

  /** Gives the nearest cars a voice each, placed to the left or right and fading with distance. */
  private passing(vehicle: Vehicle, others: readonly PassingCar[], set: (param: AudioParam, value: number) => void): void {
    const near = others.map((car) => ({ car, distance: Math.hypot(car.x - vehicle.x, car.y - vehicle.y) })).filter((n) => n.distance < HEARD_TO).sort((a, b) => a.distance - b.distance).slice(0, VOICES);
    for (const voice of this.voices) if (!near.some((n) => n.car.id === voice.car)) voice.car = undefined;
    for (const { car } of near) {
      if (this.voices.some((v) => v.car === car.id)) continue;
      const free = this.voices.find((v) => v.car === undefined);
      if (free) free.car = car.id;
    }
    const [c, s] = [Math.cos(vehicle.heading), Math.sin(vehicle.heading)];
    for (const voice of this.voices) {
      const found = near.find((n) => n.car.id === voice.car);
      if (!found) {
        set(voice.hissLevel.gain, 0);
        set(voice.engineLevel.gain, 0);
        continue;
      }
      const { car, distance } = found;
      const [dx, dy] = [car.x - vehicle.x, car.y - vehicle.y];
      const speed = Math.hypot(car.vx, car.vy);
      const closing = ((vehicle.forward * c - car.vx) * dx + (vehicle.forward * s - car.vy) * dy) / Math.max(distance, 1);
      const doppler = 1 + closing / 343;
      // Down to nothing by the edge of hearing, so that voices come and go unnoticed.
      const level = (1 / (1 + (distance / 6.5) ** 2)) * Math.min(1, (HEARD_TO - distance) / 15);
      set(voice.pan.pan, Math.max(-0.85, Math.min(0.85, (dx * s - dy * c) / Math.max(distance, 4))));
      set(voice.hiss.frequency, (520 + speed * 75) * doppler);
      set(voice.hissLevel.gain, level * Math.min(speed / 11, 1.2) ** 1.4 * 0.30);
      // Geared so that it revs through the same range two or three times on the way up.
      const revs = 24 + (speed % 6) * 3.4 + speed * 1.1;
      set(voice.engine.frequency, revs * 2 * doppler);
      set(voice.engineLevel.gain, level * (0.05 + Math.max(0, Math.min(car.a, 1.5)) * 0.05));
    }
  }

  private build(): void {
    const { context } = this;
    const master = context.createDynamicsCompressor();
    master.connect(context.destination);
    this.master = master;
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
    this.setts = this.cobbles(context, master);
    this.motor = [1, 2.02, 5.9].map((ratio) => {
      const osc = context.createOscillator();
      const gain = context.createGain();
      osc.type = 'sine';
      gain.gain.value = 0;
      osc.connect(gain).connect(master);
      osc.start();
      return { osc, gain, ratio };
    });
    this.voices = Array.from({ length: VOICES }, () => this.voice(context, master));
  }

  /** Tyres slapping from sett to sett, to be played faster the faster the car goes. */
  private cobbles(context: AudioContext, output: AudioNode): { source: AudioBufferSourceNode; level: GainNode } {
    const seconds = 3;
    const buffer = context.createBuffer(1, context.sampleRate * seconds, context.sampleRate);
    const samples = buffer.getChannelData(0);
    for (let slap = 0; slap < seconds * SLAPS; slap++) {
      const start = Math.floor(((slap + Math.random() * 0.35) / SLAPS) * context.sampleRate);
      const strength = 0.35 + Math.random() * 0.65;
      let smooth = 0;
      for (let i = 0; i < context.sampleRate * 0.03; i++) {
        smooth += (Math.random() * 2 - 1 - smooth) * 0.09;
        const at = (start + i) % samples.length;
        samples[at] = samples[at]! + smooth * strength * Math.exp(-i / (context.sampleRate * 0.007)) * 2.2;
      }
    }
    const source = context.createBufferSource();
    const muffle = context.createBiquadFilter();
    const level = context.createGain();
    source.buffer = buffer;
    source.loop = true;
    muffle.type = 'lowpass';
    muffle.frequency.value = 620;
    level.gain.value = 0;
    source.connect(muffle).connect(level).connect(output);
    source.start();
    return { source, level };
  }

  /** One bird somewhere about: a sparrow's few flat chirps, or a phrase of a blackbird's whistle. */
  private sing(now: number, level: number): void {
    const { context } = this;
    const pan = context.createStereoPanner();
    pan.pan.value = Math.random() * 1.6 - 0.8;
    pan.connect(this.master);
    const blackbird = Math.random() < 0.35;
    const loudness = level * (0.25 + Math.random() * 0.75) * (blackbird ? 0.022 : 0.016);
    const notes = blackbird ? 4 + Math.floor(Math.random() * 4) : 2 + Math.floor(Math.random() * 5);
    let at = now + 0.05;
    for (let i = 0; i < notes; i++) {
      const osc = context.createOscillator();
      const gain = context.createGain();
      const long = blackbird ? 0.12 + Math.random() * 0.22 : 0.05 + Math.random() * 0.04;
      const pitch = blackbird ? 1700 + Math.random() * 1100 : 3300 + Math.random() * 900;
      osc.type = 'sine';
      osc.frequency.setValueAtTime(pitch * (blackbird ? 1 : 1.25), at);
      osc.frequency.linearRampToValueAtTime(pitch * (blackbird ? 0.9 + Math.random() * 0.25 : 0.8), at + long);
      gain.gain.setValueAtTime(0, at);
      gain.gain.linearRampToValueAtTime(loudness, at + 0.012);
      gain.gain.setTargetAtTime(0, at + long * 0.6, long * 0.18);
      osc.connect(gain).connect(pan);
      osc.start(at);
      osc.stop(at + long * 1.8);
      if (i === notes - 1) osc.onended = () => pan.disconnect();
      at += long + (blackbird ? 0.03 + Math.random() * 0.1 : 0.12 + Math.random() * 0.25);
    }
  }

  private voice(context: AudioContext, output: AudioNode): Voice {
    const source = context.createBufferSource();
    const hiss = context.createBiquadFilter();
    const hissLevel = context.createGain();
    const engine = context.createOscillator();
    const muffler = context.createBiquadFilter();
    const engineLevel = context.createGain();
    const pan = context.createStereoPanner();
    source.buffer = this.noise;
    source.loop = true;
    hiss.type = 'bandpass';
    hiss.Q.value = 0.45;
    engine.type = 'sawtooth';
    muffler.type = 'lowpass';
    muffler.frequency.value = 210;
    hissLevel.gain.value = engineLevel.gain.value = 0;
    source.connect(hiss).connect(hissLevel).connect(pan);
    engine.connect(muffler).connect(engineLevel).connect(pan);
    pan.connect(output);
    source.start(0, Math.random() * 3);
    engine.start();
    return { car: undefined, hiss, hissLevel, engine, engineLevel, pan };
  }

  private thump(strength: number): void {
    const { context } = this;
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
