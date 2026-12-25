// Many views in one sitting, a second or so each: node tools/tour.mjs OUTDIR VIEW,VIEW... [WIDTHxHEIGHT]
// A view is a place, as for shot.mjs (300, wey:120, farncombe:-40), or a place and a camera to look from, as for look.mjs:
// 'town:75/back,side,up/ahead,side,up/lens', with views then separated by spaces, and _ for spaces in names. Files are numbered in order: 00.png, 01.png...
// A place can also be any street on the map ('Busbridge Lane:200', in metres from one end, or 'Busbridge Lane:50%'), or a point and a bearing (@-120;340;90,
// in degrees anticlockwise from east).
// Needs `npm run dev`, or another server with PORT set.
import { mkdirSync } from 'node:fs';
import { chromium } from 'playwright';

const [out, list, size = '960x540'] = process.argv.slice(2);
if (!out || !list) throw new Error('Usage: tour.mjs OUTDIR VIEW,VIEW... [WIDTHxHEIGHT]');
const [width, height] = size.split('x').map(Number);
const views = list.trim().split(list.includes('/') ? /\s+/ : ',').map((text) => {
  const [place, eye, target, lens = '40'] = text.split('/');
  const [road, at] = place.startsWith('@') ? [place, 0] : place.includes(':') ? place.split(':') : ['town', place];
  const triple = (s) => s?.split(',').map(Number);
  return { road: road.replaceAll('_', ' '), at: at.endsWith?.('%') ? at : Number(at), eye: triple(eye), target: triple(target), lens: Number(lens) };
});
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
page.on('pageerror', (e) => console.log('pageerror', e.message.slice(0, 300)));
await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?still&ratio=1&road=town&s=300`);
await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 180000 });
await page.evaluate(async () => {
  for (const id of ['hud', 'help', 'credits', 'map', 'cog']) document.getElementById(id).style.display = 'none';
  const read = async (file) => (await fetch(`/assets/world/${file}.json`)).json();
  const [{ routes }, { roads }] = [await read('world'), await read('map')];
  // Join up each street's pieces, starting from the longest.
  const same = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.3;
  const named = {};
  for (const { name, line } of roads) if (name) (named[name] ??= []).push([...line]);
  for (const [name, pieces] of Object.entries(named)) {
    pieces.sort((a, b) => b.length - a.length);
    const whole = pieces.shift();
    for (let k = 0; k < pieces.length; k++) {
      const p = pieces[k];
      if (same(p[0], whole.at(-1))) whole.push(...p.slice(1));
      else if (same(p.at(-1), whole.at(-1))) whole.push(...p.reverse().slice(1));
      else if (same(p.at(-1), whole[0])) whole.unshift(...p.slice(0, -1));
      else if (same(p[0], whole[0])) whole.unshift(...p.reverse().slice(0, -1));
      else continue;
      pieces.splice(k, 1);
      k = -1;
    }
    routes[name] ??= whole;
  }
  window.routes = routes;
});
for (const [i, view] of views.entries()) {
  await page.evaluate(({ road, at, eye, target, lens }) => {
    window.game.pin(eye && [eye, target, lens]);
    if (road.startsWith('@')) {
      const [x, y, degrees] = road.slice(1).split(';').map(Number);
      return window.game.goTo({ x, y, heading: (degrees * Math.PI) / 180 });
    }
    const route = window.routes[road];
    if (!route) throw new Error(`No road called ${road}`);
    const length = (j) => Math.hypot(route[j][0] - route[j - 1][0], route[j][1] - route[j - 1][1]);
    if (typeof at === 'string') at = (parseFloat(at) / 100) * route.slice(1).reduce((sum, _, j) => sum + length(j + 1), 0);
    let left = Math.abs(at);
    let k = 1;
    while (left > length(k)) {
      left -= length(k++);
      if (k === route.length) throw new Error(`${road}:${at} is past the end of the road`);
    }
    const [[ax, ay], [bx, by]] = [route[k - 1], route[k]];
    const t = left / length(k);
    return window.game.goTo({ x: ax + (bx - ax) * t, y: ay + (by - ay) * t, heading: Math.atan2(by - ay, bx - ax) + (at < 0 || Object.is(at, -0) ? Math.PI : 0) });
  }, view);
  const from = await page.evaluate(() => Number(document.documentElement.dataset.frames));
  await page.waitForFunction((n) => Number(document.documentElement.dataset.frames) > n + 20, from, { timeout: 60000 });
  await page.screenshot({ path: `${out}/${String(i).padStart(2, '0')}.png` });
}
await browser.close();
