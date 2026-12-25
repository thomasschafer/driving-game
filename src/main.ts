import * as THREE from 'three/webgpu';
import { densityFogFactor, fog, vec3 } from 'three/tsl';
import { Assets } from './assets';
import { CarAudio } from './audio';
import { ChaseCamera } from './camera';
import { CarModel } from './car/model';
import { EX90 } from './car/spec';
import { Vehicle } from './car/vehicle';
import { Input } from './input';
import { AdaptiveResolution, isTouch, qualityAt } from './quality';
import { SettingsPanel } from './panel';
import { CAMERAS, loadSettings, saveSettings, settingsWork } from './settings';
import { BigMap } from './bigmap';
import { Minimap } from './minimap';
import { BRICK } from './world/materials';
import { loadPeople } from './people';
import { Places } from './people/places';
import { createPipeline, LOOK } from './render/pipeline';
import { Reflections } from './render/reflections';
import { loadSky } from './render/sky';
import { createSun } from './render/sun';
import { TouchControls } from './touch';
import { describe, report } from './report';
import { Fleet, trafficShapes } from './traffic/fleet';
import { Roads } from './traffic/roads';
import { type Player, Traffic } from './traffic/simulation';
import { CarModels } from './world/cars';
import { World } from './world/world';
import { type Place, RoadMap } from './world/roadmap';
import { Parked } from './world/parked';
import { Street } from './world/street';
import { loadTrees } from './world/trees';

const MPH = 2.23694;

function element(id: string): HTMLElement {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing #${id}`);
  return found;
}

async function play(): Promise<void> {
  if (!navigator.gpu) throw new Error('This game needs WebGPU. Try a recent version of Chrome.');
  const renderer = new THREE.WebGPURenderer({ antialias: false, powerPreference: 'high-performance' });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  await renderer.init();
  watchGraphics(renderer);
  element('stage').append(renderer.domElement);

  const params = new URLSearchParams(location.search);
  const loaded = loadSettings(params);
  let { settings } = loaded;
  const quality = qualityAt(settings.levels);
  const assets = await Assets.open(`${import.meta.env.BASE_URL}assets`, quality.smallTextures, quality.carModel, showProgress);
  const scene = new THREE.Scene();
  // Summer haze, which also softens the far edge of the map.
  scene.fogNode = fog(vec3(0.62, 0.72, 0.86), densityFogFactor(0.00045));
  const [sky, ground, roadMap] = await Promise.all([loadSky(assets), World.meta(assets), RoadMap.load(assets)]);
  scene.add(sky.dome);

  const reflections = new Reflections(renderer, scene, quality.reflectionSize);
  const asking = parseSpawn(params.get('at') ?? takeResume());
  const spawn = (asking && ground.exists(asking.x, asking.y) ? asking : undefined) ?? alongRoute(params.get('s'), ground.meta.routes[params.get('road') ?? 'town']) ?? ground.meta.spawn;
  const places = new Places();
  const [street, trees, cars, roads, model] = await Promise.all([Street.load(assets, quality, reflections.texture), loadTrees(assets, quality), CarModels.load(assets, quality, reflections.texture), Roads.load(assets), CarModel.load(assets, EX90, reflections, sky.sunDirection, ground, quality)]);
  const parked = new Parked(cars, quality);
  const world = new World(assets, ground, street, parked, places, quality);
  await world.arrive(spawn.x, spawn.y);
  const people = await loadPeople(assets, ground, quality, reflections.texture, places, spawn, params.has('still'));
  scene.add(street.root, trees.root, parked.root, cars.crowds.root, model.root, people.root);

  let vehicle = new Vehicle(EX90, ground, spawn);
  const chase = new ChaseCamera(vehicle, ground, CAMERAS[settings.camera]);
  // Views that are frozen for comparing leave the traffic out unless they ask for it.
  const traffic = { count: Number(params.get('traffic') ?? (params.has('still') ? 0 : quality.traffic)), shapes: trafficShapes(cars, ground.meta.cars), random: Math.random };
  if (!(traffic.count >= 0 && traffic.count <= quality.traffic)) throw new Error(`?traffic= should be from 0 to ${quality.traffic}`);
  let others = new Traffic(roads, ground, traffic, playerOf(vehicle));
  const fleet = new Fleet(cars, ground, quality, ground.meta.cars, Math.random);
  scene.add(fleet.root);
  const sun = createSun(scene, sky, quality, chase.camera);
  const environment = new THREE.PMREMGenerator(renderer);
  const skyOnly = new THREE.Scene();
  skyOnly.add(sky.dome.clone());
  scene.environment = environment.fromScene(skyOnly, 0, 1, 5000).texture;
  environment.dispose();

  const pipeline = createPipeline(renderer, scene, chase.camera, quality.effects);
  const probe = new THREE.Vector3();
  const place = () => probe.set(vehicle.x, vehicle.z + Reflections.HEIGHT, -vehicle.y);

  /** Put a new car somewhere, with everything around it to match. */
  const start = (at: Place) => {
    vehicle = new Vehicle(EX90, ground, at);
    chase.follow(vehicle);
    others = new Traffic(roads, ground, traffic, playerOf(vehicle));
    people.reset(at);
    sun.withShadowsHeld(() => reflections.refresh(place(), [model.solid]));
  };
  const triple = (name: string) => (params.get(name) ?? '').split(',').map(Number);
  /** A camera fixed to the car, for looking at things: where from, where to, and the lens in degrees. */
  let pinned: readonly [eye: readonly number[], target: readonly number[], fov: number] | undefined = import.meta.env.DEV && params.has('eye') ? [triple('eye'), triple('target'), Number(params.get('fov') ?? 40)] : undefined;
  const audio = new CarAudio();
  const asked = params.get('ratio');
  let ratio = asked === null ? settings.resolution : Math.min(devicePixelRatio, Number(asked));
  if (!(ratio > 0)) throw new Error(`Bad ?ratio= value: ${asked}`);
  const adaptive = new AdaptiveResolution(ratio, (lower) => {
    ratio = lower;
    resize();
  });
  const reset = () => start(roadMap.parkingFor(EX90, ground, vehicle.x, vehicle.y, vehicle.heading));
  const waiting = element('waiting');
  /** Go to another part of the world, once enough of it has loaded. The place is only chosen then, as it depends on what's there. */
  let travelling = false;
  const travel = async (near: { x: number; y: number }, name: string, choose: () => Place) => {
    travelling = true;
    waiting.textContent = `Loading ${name}…`;
    waiting.hidden = false;
    try {
      await world.arrive(near.x, near.y);
      start(choose());
    } finally {
      travelling = false;
    }
  };
  const bigMap = new BigMap(element('atlas') as HTMLDialogElement, roadMap, () => vehicle, (to) => void travel(to, to.road.name ?? 'the road', () => roadMap.parkingFor(EX90, ground, to.x, to.y)).catch(fail));
  if (import.meta.env.DEV) Object.assign(window, { game: { THREE, audio, chase, camera: chase.camera, look: LOOK, brick: BRICK, sunlight: sun.light, scene, model, sun, renderer, people, bigMap, goTo: async (at: Place) => { await travel(at, 'it', () => at); await world.complete(at.x, at.y, quality); }, pin: (view: typeof pinned) => (pinned = view), get vehicle() { return vehicle; }, get traffic() { return others; } } });
  const settingsPage = element('settings') as HTMLDialogElement;
  new SettingsPanel(settings, {
    live(chosen) {
      if (chosen.resolution !== settings.resolution || chosen.adaptive !== settings.adaptive) {
        ratio = chosen.resolution;
        adaptive.restart(ratio);
        resize();
      }
      settings = chosen;
      chase.view = CAMERAS[settings.camera];
      element('rate').hidden = !settings.showSpeed;
      saveSettings(settings, false);
    },
    reload(chosen) {
      saveSettings(chosen, true);
      keepResume(vehicle);
      const plain = new URL(location.href);
      for (const name of ['quality', 'ratio']) plain.searchParams.delete(name);
      location.replace(plain);
    },
  });
  element('rate').hidden = !settings.showSpeed;
  const input = new Input();
  const touch = isTouch ? new TouchControls(() => reset()) : undefined;
  document.body.classList.toggle('touch', isTouch);
  input.onReset = reset;
  input.onMap = () => bigMap.open();

  const resize = () => {
    // Some browsers report no size at all for a moment while a phone turns.
    if (innerWidth < 1 || innerHeight < 1) return;
    renderer.setPixelRatio(ratio);
    renderer.setSize(innerWidth, innerHeight);
    chase.camera.aspect = innerWidth / innerHeight;
    chase.camera.updateProjectionMatrix();
  };
  addEventListener('resize', resize);
  resize();
  chase.snap();
  model.update(vehicle, false);
  fleet.update(others, chase.camera.position, 0);
  people.update(0, playerOf(vehicle), chase.camera, others.cars);
  // Building the shaders blocks the page for a while, so let the message appear first.
  element('stage-name').textContent = 'Preparing the graphics…';
  await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
  const preparing = performance.now();
  // The shadows follow whichever camera renders first, so the main view has to.
  sun.update();
  pipeline.render();
  sun.withShadowsHeld(() => reflections.refresh(place(), [model.solid]));

  const speed = element('speed');
  element('message').hidden = true;
  element('hud').hidden = false;
  const chart = element('map') as HTMLCanvasElement;
  chart.hidden = false;
  chart.addEventListener('click', () => bigMap.open());
  const minimap = new Minimap(chart, roadMap.data);
  const help = element('help');
  help.hidden = isTouch;
  setTimeout(() => (help.style.opacity = '0'), 8000);

  const frozen = params.has('still');
  let last = performance.now();
  report(`ready: ${innerWidth}x${innerHeight} at ratio ${ratio}, shaders ${Math.round(last - preparing)} ms`);
  // Frames stop while the page is out of sight, so only what's between two frames in sight counts.
  const times: number[] = [];
  let hidden = 0;
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) hidden++;
  });
  const summary = () => {
    const sorted = [...times].sort((a, b) => a - b);
    const total = sorted.reduce((sum, t) => sum + t, 0);
    const at = (share: number) => (sorted[Math.floor(sorted.length * share)] ?? 0) * 1000;
    return `${(sorted.length / Math.max(total, 1e-3)).toFixed(0)} fps, typical frame ${at(0.5).toFixed(0)} ms, slowest twentieth ${at(0.95).toFixed(0)} ms, resolution ${ratio.toFixed(2)}, hidden ${hidden} times, ${JSON.stringify(settings.levels)}`;
  };
  for (const seconds of [15, 60, 300]) setTimeout(() => {
    report(`after ${seconds} s: ${summary()}`);
    times.length = 0;
  }, seconds * 1000);
  setTimeout(settingsWork, 8000);
  if (loaded.dropped) report('settings dropped, as the game did not get going with them');
  let recent = { frames: 0, seconds: 0 };
  let frames = 0;
  const frame = () => {
    const now = performance.now();
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    if (!document.hidden && dt < 0.1) times.push(dt);
    recent.frames++;
    recent.seconds += dt;
    if (recent.seconds > 0.5) {
      element('rate').textContent = `${Math.round(recent.frames / recent.seconds)} fps at ${Math.round(innerWidth * ratio)} × ${Math.round(innerHeight * ratio)}`;
      recent = { frames: 0, seconds: 0 };
    }
    if (!travelling) {
      world.update(vehicle.x, vehicle.y);
      const ready = world.drivable(vehicle.x, vehicle.y);
      if (!ready) waiting.textContent = 'Loading the road ahead…';
      waiting.hidden = ready;
    }
    const reading = settingsPage.open || bigMap.isOpen || !waiting.hidden;
    const paused = frozen || reading;
    const keys = input.read(dt);
    const controls = touch?.merge(keys) ?? keys;
    if (!frozen && settings.adaptive) adaptive.frame(dt);
    const player = playerOf(vehicle);
    if (dt > 0 && !reading) others.update(dt, player, { x: chase.camera.position.x, y: -chase.camera.position.z });
    people.update(paused ? 0 : dt, player, chase.camera, others.cars);
    vehicle.obstacles = [...others.cars.filter((c) => Math.hypot(c.x - vehicle.x, c.y - vehicle.y) < 12), ...people.obstaclesNear(vehicle.x, vehicle.y, 12)];
    if (!paused) vehicle.update(dt, controls);
    audio.update(vehicle, controls.throttle, others.cars);
    if (pinned) chase.pin(...pinned);
    else chase.update(frozen ? 0 : dt);
    model.update(vehicle, controls.brake > 0.02 && !vehicle.reversing);
    fleet.update(others, chase.camera.position, dt);
    sun.update();
    trees.update(chase.camera);
    for (const part of [street, parked]) part.update(chase.camera.position);
    pipeline.render();
    pipeline.meter(dt);
    if (frames % quality.reflectionInterval === 0) sun.withShadowsHeld(() => reflections.step(place(), [model.solid]));
    minimap.update(vehicle, dt);
    speed.textContent = String(Math.round(Math.abs(vehicle.forward) * MPH));
    document.documentElement.dataset.frames = String(++frames);
  };
  renderer.setAnimationLoop(frame);
  stop = () => {
    renderer.setAnimationLoop(null);
    audio.silence();
  };
  await world.complete(vehicle.x, vehicle.y, quality);
  document.documentElement.dataset.complete = 'yes';
}

/** The player's car as the traffic sees it. */
function playerOf(vehicle: Vehicle): Player {
  const { spec, x, y, heading, forward, lateral } = vehicle;
  const [c, s] = [Math.cos(heading), Math.sin(heading)];
  const middle = spec.cgToFront - spec.wheelbase / 2;
  return { x: x + middle * c, y: y + middle * s, heading, halfLength: spec.length / 2, halfWidth: spec.width / 2, vx: forward * c - lateral * s, vy: forward * s + lateral * c };
}

const RESUME = 'resume';

/** Remember where the car is, to carry on from there when the page has loaded again. */
function keepResume({ x, y, heading }: Vehicle): void {
  try {
    sessionStorage.setItem(RESUME, [x.toFixed(2), y.toFixed(2), ((heading * 180) / Math.PI).toFixed(1)].join(','));
  } catch (error) {
    console.info('Place not kept:', error);
  }
}

function takeResume(): string | null {
  try {
    const place = sessionStorage.getItem(RESUME);
    sessionStorage.removeItem(RESUME);
    return place;
  } catch {
    return null;
  }
}

/** ?at=x,y,headingInDegrees starts somewhere else, for looking at one spot. */
function parseSpawn(text: string | null): { x: number; y: number; heading: number } | undefined {
  if (!text) return undefined;
  const [x, y, degrees] = text.split(',').map(Number);
  if (x === undefined || y === undefined || degrees === undefined || ![x, y, degrees].every(Number.isFinite)) {
    throw new Error(`Bad ?at= value: ${text}`);
  }
  return { x, y, heading: (degrees * Math.PI) / 180 };
}

/** ?s=metres starts that far along the High Street, or another ?road=; a negative number faces the other way. */
function alongRoute(text: string | null, route: readonly (readonly [number, number])[] | undefined): { x: number; y: number; heading: number } | undefined {
  if (!text) return undefined;
  if (!route) throw new Error('No such ?road=');
  const signed = Number(text);
  if (!Number.isFinite(signed)) throw new Error(`Bad ?s= value: ${text}`);
  let left = Math.abs(signed);
  for (let i = 1; i < route.length; i++) {
    const [ax, ay] = route[i - 1]!;
    const [bx, by] = route[i]!;
    const length = Math.hypot(bx - ax, by - ay);
    if (left <= length) {
      const heading = Math.atan2(by - ay, bx - ax) + (signed < 0 ? Math.PI : 0);
      return { x: ax + ((bx - ax) * left) / length, y: ay + ((by - ay) * left) / length, heading };
    }
    left -= length;
  }
  throw new Error(`?s=${text} is past the end of the road`);
}

function showProgress(share: number): void {
  const percent = Math.floor(share * 100);
  element('percent').textContent = `${percent}%`;
  element('bar').style.width = `${percent}%`;
  element('progress').setAttribute('aria-valuenow', String(percent));
}

/** Stops the game, once it's running. */
let stop: () => void = () => {};

function fail(error: unknown): void {
  stop();
  console.error(error);
  report(`failed: ${describe(error)}`);
  const message = element('message');
  message.hidden = false;
  message.textContent = `${describe(error)}. Reload the page to try again.`;
}

/** Say so when the graphics device rejects something or gives up, instead of leaving a black screen. */
function watchGraphics(renderer: THREE.WebGPURenderer): void {
  const { device } = renderer.backend as unknown as { device?: GPUDevice };
  if (!device) throw new Error('This browser could not start WebGPU');
  const { maxTextureDimension2D, maxBufferSize, maxInterStageShaderVariables } = device.limits;
  report(`starting: ${navigator.userAgent}; ${JSON.stringify({ maxTextureDimension2D, maxBufferSize, maxInterStageShaderVariables })}`);
  let reported = 0;
  device.addEventListener('uncapturederror', (event) => {
    if (reported++ < 5) report(`graphics error: ${event.error.message}`);
  });
  void device.lost.then((info) => fail(new Error(`The graphics device stopped (${info.reason}) ${info.message}`)));
}

play().catch(fail);
