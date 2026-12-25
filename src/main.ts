import * as THREE from 'three/webgpu';
import { densityFogFactor, fog, vec3 } from 'three/tsl';
import { Assets } from './assets';
import { CarAudio } from './audio';
import { ChaseCamera } from './camera';
import { CarModel } from './car/model';
import { EX90 } from './car/spec';
import { Vehicle } from './car/vehicle';
import { Input } from './input';
import { AdaptiveResolution, chooseQuality, isTouch } from './quality';
import { Minimap } from './minimap';
import { BRICK } from './world/materials';
import { loadPeople } from './people';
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
import { Ground } from './world/ground';
import { loadParked } from './world/parked';
import { loadStreet } from './world/street';
import { loadTrees } from './world/trees';

const MPH = 2.23694;

function element(id: string): HTMLElement {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing #${id}`);
  return found;
}

async function start(): Promise<void> {
  if (!navigator.gpu) throw new Error('This game needs WebGPU. Try a recent version of Chrome.');
  const renderer = new THREE.WebGPURenderer({ antialias: false, powerPreference: 'high-performance' });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  await renderer.init();
  watchGraphics(renderer);
  element('stage').append(renderer.domElement);

  const params = new URLSearchParams(location.search);
  const quality = chooseQuality(params);
  const assets = new Assets(`${import.meta.env.BASE_URL}assets`, quality.smallTextures, quality.carModel, showProgress);
  const scene = new THREE.Scene();
  // Summer haze, which also softens the far edge of the map.
  scene.fogNode = fog(vec3(0.62, 0.72, 0.86), densityFogFactor(0.00045));
  const [sky, ground] = await Promise.all([loadSky(assets), Ground.load(assets)]);
  scene.add(sky.dome);

  const reflections = new Reflections(renderer, scene, quality.reflectionSize);
  const loadingCars = CarModels.load(assets, quality, reflections.texture);
  const spawn = parseSpawn(params.get('at')) ?? alongRoute(params.get('s'), ground.meta.routes[params.get('road') ?? 'town']) ?? ground.meta.spawn;
  const [street, trees, cars, parked, roads, model, people] = await Promise.all([loadStreet(assets, quality, reflections.texture), loadTrees(assets, quality), loadingCars, loadParked(assets, quality, loadingCars), Roads.load(assets), CarModel.load(assets, quality.carModel, EX90, reflections.near(quality.reflectionSteps)), loadPeople(assets, ground, quality, reflections.texture, spawn, params.has('still'))]);
  scene.add(street.root, trees.root, parked.root, cars.crowds.root, model.root, people.root);

  let vehicle = new Vehicle(EX90, ground, spawn);
  const chase = new ChaseCamera(vehicle, ground);
  // Views that are frozen for comparing leave the traffic out unless they ask for it.
  const traffic = { count: Number(params.get('traffic') ?? (params.has('still') ? 0 : quality.traffic)), shapes: trafficShapes(cars, parked.cars), random: Math.random };
  if (!(traffic.count >= 0 && traffic.count <= quality.traffic)) throw new Error(`?traffic= should be from 0 to ${quality.traffic}`);
  let others = new Traffic(roads, ground, traffic, playerOf(vehicle));
  const fleet = new Fleet(cars, ground, quality, parked.cars, Math.random);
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

  const reset = () => {
    vehicle = new Vehicle(EX90, ground, spawn);
    chase.follow(vehicle);
    others = new Traffic(roads, ground, traffic, playerOf(vehicle));
    people.reset(spawn);
    sun.withShadowsHeld(() => reflections.refresh(place(), [model.solid]));
  };
  const audio = new CarAudio();
  if (import.meta.env.DEV) Object.assign(window, { game: { THREE, audio, camera: chase.camera, look: LOOK, brick: BRICK, sunlight: sun.light, scene, model, sun, renderer, people, get vehicle() { return vehicle; }, get traffic() { return others; } } });
  const asked = Number(params.get('ratio') ?? quality.pixelRatio);
  if (!(asked > 0)) throw new Error(`Bad ?ratio= value: ${params.get('ratio')}`);
  let ratio = Math.min(devicePixelRatio, asked);
  const adaptive = new AdaptiveResolution(ratio, (lower) => {
    ratio = lower;
    resize();
  });
  const input = new Input();
  const touch = isTouch ? new TouchControls(() => reset()) : undefined;
  document.body.classList.toggle('touch', isTouch);
  input.onReset = reset;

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
  const minimap = new Minimap(chart, ground.meta);
  const help = element('help');
  help.hidden = isTouch;
  setTimeout(() => (help.style.opacity = '0'), 8000);

  const frozen = params.has('still');
  const triple = (name: string) => (params.get(name) ?? '').split(',').map(Number);
  const pinned = import.meta.env.DEV && params.has('eye') ? ([triple('eye'), triple('target'), Number(params.get('fov') ?? 40)] as const) : undefined;
  let last = performance.now();
  report(`ready: ${innerWidth}x${innerHeight} at ratio ${ratio}, shaders ${Math.round(last - preparing)} ms`);
  setTimeout(() => report(`after 15 s: ${(frames / 15).toFixed(0)} fps, ratio ${ratio.toFixed(2)}`), 15000);
  let frames = 0;
  const frame = () => {
    const now = performance.now();
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    const keys = input.read(dt);
    const controls = touch?.merge(keys) ?? keys;
    if (!frozen) adaptive.frame(dt);
    const player = playerOf(vehicle);
    if (dt > 0) others.update(dt, player, { x: chase.camera.position.x, y: -chase.camera.position.z });
    people.update(frozen ? 0 : dt, player, chase.camera, others.cars);
    vehicle.obstacles = [...others.cars.filter((c) => Math.hypot(c.x - vehicle.x, c.y - vehicle.y) < 12), ...people.obstaclesNear(vehicle.x, vehicle.y, 12)];
    if (!frozen) vehicle.update(dt, controls);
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
  await street.loadRest();
  document.documentElement.dataset.complete = 'yes';
}

/** The player's car as the traffic sees it. */
function playerOf(vehicle: Vehicle): Player {
  const { spec, x, y, heading, forward, lateral } = vehicle;
  const [c, s] = [Math.cos(heading), Math.sin(heading)];
  const middle = spec.cgToFront - spec.wheelbase / 2;
  return { x: x + middle * c, y: y + middle * s, heading, halfLength: spec.length / 2, halfWidth: spec.width / 2, vx: forward * c - lateral * s, vy: forward * s + lateral * c };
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

start().catch(fail);
