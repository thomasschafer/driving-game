// Many views in one sitting, a second or so each: node tools/tour.mjs OUTDIR VIEW,VIEW... [WIDTHxHEIGHT]
// A view is a place, as for shot.mjs (300, wey:120, farncombe:-40), or a place and a camera to look from, as for look.mjs:
// 'town:75/back,side,up/ahead,side,up/lens', with views then separated by spaces. Files are numbered in order: 00.png, 01.png...
// Needs `npm run dev`, or another server with PORT set.
import { mkdirSync } from 'node:fs';
import { chromium } from 'playwright';

const [out, list, size = '960x540'] = process.argv.slice(2);
if (!out || !list) throw new Error('Usage: tour.mjs OUTDIR VIEW,VIEW... [WIDTHxHEIGHT]');
const [width, height] = size.split('x').map(Number);
const views = list.trim().split(list.includes('/') ? /\s+/ : ',').map((text) => {
  const [place, eye, target, lens = '40'] = text.split('/');
  const [road, at] = place.includes(':') ? place.split(':') : ['town', place];
  const triple = (s) => s?.split(',').map(Number);
  return { road, at: Number(at), eye: triple(eye), target: triple(target), lens: Number(lens) };
});
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
page.on('pageerror', (e) => console.log('pageerror', e.message.slice(0, 300)));
await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?still&ratio=1&road=town&s=300`);
await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 180000 });
await page.evaluate(async () => {
  for (const id of ['hud', 'help', 'credits', 'map']) document.getElementById(id).style.display = 'none';
  // Pressing R puts the car back at its starting point, so moving that point moves the car.
  const { people, model, camera, THREE } = window.game;
  const reset = people.reset.bind(people);
  people.reset = (spawn) => { window.start = spawn; reset(spawn); };
  const update = model.update.bind(model);
  model.update = (vehicle, braking) => {
    update(vehicle, braking);
    if (!window.pin) return;
    const { eye, target, lens } = window.pin;
    const [c, s] = [Math.cos(vehicle.heading), Math.sin(vehicle.heading)];
    const at = ([ahead, side, up]) => new THREE.Vector3(vehicle.x + ahead * c - side * s, vehicle.z + up, -(vehicle.y + ahead * s + side * c));
    camera.position.copy(at(eye));
    camera.lookAt(at(target));
    camera.fov = lens;
    camera.updateProjectionMatrix();
  };
  window.routes = (await (await fetch('/assets/ground.json')).json()).routes;
});
await page.keyboard.press('KeyR');
for (const [i, view] of views.entries()) {
  await page.evaluate(({ road, at, eye, target, lens }) => {
    const route = window.routes[road];
    if (!route) throw new Error(`No road called ${road}`);
    let left = Math.abs(at);
    let k = 1;
    const length = (j) => Math.hypot(route[j][0] - route[j - 1][0], route[j][1] - route[j - 1][1]);
    while (left > length(k)) {
      left -= length(k++);
      if (k === route.length) throw new Error(`${road}:${at} is past the end of the road`);
    }
    const [[ax, ay], [bx, by]] = [route[k - 1], route[k]];
    const t = left / length(k);
    Object.assign(window.start, { x: ax + (bx - ax) * t, y: ay + (by - ay) * t, heading: Math.atan2(by - ay, bx - ax) + (at < 0 || Object.is(at, -0) ? Math.PI : 0) });
    window.pin = eye && { eye, target, lens };
  }, view);
  await page.keyboard.press('KeyR');
  const from = await page.evaluate(() => Number(document.documentElement.dataset.frames));
  await page.waitForFunction((n) => Number(document.documentElement.dataset.frames) > n + 20, from, { timeout: 60000 });
  await page.screenshot({ path: `${out}/${String(i).padStart(2, '0')}.png` });
}
await browser.close();
