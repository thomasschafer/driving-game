import * as THREE from 'three/webgpu';
import { densityFogFactor, fog, vec3 } from 'three/tsl';
import { CarAudio } from './audio';
import { ChaseCamera } from './camera';
import { CarModel } from './car/model';
import { EX90 } from './car/spec';
import { Vehicle } from './car/vehicle';
import { Input } from './input';
import { AdaptiveResolution, chooseQuality, isTouch } from './quality';
import { createPipeline } from './render/pipeline';
import { Reflections } from './render/reflections';
import { loadSky } from './render/sky';
import { createSun } from './render/sun';
import { TouchControls } from './touch';
import { Ground } from './world/ground';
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
  element('stage').append(renderer.domElement);

  const params = new URLSearchParams(location.search);
  const quality = chooseQuality(params);
  const base = `${import.meta.env.BASE_URL}assets`;
  const scene = new THREE.Scene();
  // Summer haze, which also softens the far edge of the map.
  scene.fogNode = fog(vec3(0.62, 0.72, 0.86), densityFogFactor(0.0007));
  const [sky, ground] = await Promise.all([loadSky(base, Math.max(quality.textureSize, 2048)), Ground.load(base)]);
  scene.add(sky.dome);

  const reflections = new Reflections(renderer, scene, quality.reflectionSize);
  const [street, trees, model] = await Promise.all([loadStreet(base, quality, reflections.texture), loadTrees(base), CarModel.load(`${base}/${quality.carModel}`, EX90, reflections.texture)]);
  scene.add(street, trees, model.root);

  const spawn = parseSpawn(params.get('at')) ?? alongRoute(params.get('s'), ground.meta.route) ?? ground.meta.spawn;
  let vehicle = new Vehicle(EX90, ground, spawn);
  let chase = new ChaseCamera(vehicle, ground);
  const sun = createSun(scene, sky, quality, () => chase.camera);
  const environment = new THREE.PMREMGenerator(renderer);
  const skyOnly = new THREE.Scene();
  skyOnly.add(sky.dome.clone());
  scene.environment = environment.fromScene(skyOnly, 0, 1, 5000).texture;

  let pipeline = createPipeline(renderer, scene, chase.camera, quality.effects);
  const probe = new THREE.Vector3();
  const place = () => probe.set(vehicle.x, vehicle.z + 1.1, -vehicle.y);

  const reset = () => {
    vehicle = new Vehicle(EX90, ground, spawn);
    const { aspect } = chase.camera;
    chase = new ChaseCamera(vehicle, ground);
    chase.camera.aspect = aspect;
    chase.snap();
    pipeline = createPipeline(renderer, scene, chase.camera, quality.effects);
    sun.rebuild();
  };
  if (import.meta.env.DEV) Object.assign(window, { game: { scene, model, sun, renderer, get vehicle() { return vehicle; } } });
  let ratio = Math.min(devicePixelRatio, Number(params.get('ratio') ?? quality.pixelRatio));
  const adaptive = new AdaptiveResolution(ratio, (lower) => {
    ratio = lower;
    resize();
  });
  const input = new Input();
  const touch = isTouch ? new TouchControls(() => reset()) : undefined;
  document.body.classList.toggle('touch', isTouch);
  const audio = new CarAudio();
  input.onReset = reset;

  const resize = () => {
    renderer.setPixelRatio(ratio);
    renderer.setSize(innerWidth, innerHeight);
    chase.camera.aspect = innerWidth / innerHeight;
    chase.camera.updateProjectionMatrix();
  };
  addEventListener('resize', resize);
  resize();
  chase.snap();
  model.update(vehicle, false);
  // The shadows follow whichever camera renders first, so the main view has to.
  sun.update();
  pipeline.render();
  sun.withShadowsHeld(() => reflections.refresh(place(), [model.root]));

  const speed = element('speed');
  element('message').hidden = true;
  element('hud').hidden = false;
  const help = element('help');
  help.hidden = isTouch;
  setTimeout(() => (help.style.opacity = '0'), 8000);

  const frozen = params.has('still');
  let last = performance.now();
  let frames = 0;
  const frame = () => {
    const now = performance.now();
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    const keys = input.read(dt);
    const controls = touch?.merge(keys) ?? keys;
    if (!frozen) adaptive.frame(dt);
    if (!frozen) vehicle.update(dt, controls);
    audio.update(vehicle, controls.throttle);
    chase.update(frozen ? 0 : dt);
    model.update(vehicle, controls.brake > 0.02 && !vehicle.reversing);
    sun.update();
    pipeline.render();
    if (frames % quality.reflectionInterval === 0) sun.withShadowsHeld(() => reflections.step(place(), [model.root]));
    speed.textContent = String(Math.round(Math.abs(vehicle.forward) * MPH));
    document.documentElement.dataset.frames = String(++frames);
  };
  renderer.setAnimationLoop(frame);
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

/** ?s=metres starts that far along the main road; a negative number faces the other way. */
function alongRoute(text: string | null, route: Ground['meta']['route']): { x: number; y: number; heading: number } | undefined {
  if (!text) return undefined;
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

start().catch((error: unknown) => {
  console.error(error);
  const message = element('message');
  message.hidden = false;
  message.textContent = error instanceof Error ? error.message : String(error);
});
