// Screenshots of the running game from fixed viewpoints: node tools/shot.mjs OUTDIR [view,view...] [WIDTHxHEIGHT]
// Needs `npm run dev`, or another server with PORT set. Also prints console errors and the average frame time.
import { chromium } from 'playwright';

// Metres along the main road from Bridge Road; negative faces back the way.
const VIEWS = { bridge: 60, sun: 150, kings: 215, spawn: 300, costa: 380, pepperpot: 490, end: 590, back: -470, east: -330 };
const [out = 'shots', list = 'spawn', size = '1280x720'] = process.argv.slice(2);
const [width, height] = size.split('x').map(Number);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && console.log(m.type(), m.text().slice(0, 400)));
page.on('pageerror', (e) => console.log('pageerror', e.message.slice(0, 400)));
for (const name of list.split(',')) {
  // Such as wey:120, for another road.
  const [road, place] = name.includes(':') ? name.split(':') : ['', name];
  const at = VIEWS[place] ?? Number(place);
  if (!Number.isFinite(at)) throw new Error(`Unknown view ${name}`);
  await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?still&ratio=1${road ? `&road=${road}` : ''}&s=${at}`);
  await page.waitForFunction(() => Number(document.documentElement.dataset.frames) > 40 || !document.getElementById('message').hidden && !/Loading/.test(document.getElementById('message').textContent), null, { timeout: 90000 });
  await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 90000 });
  await page.waitForTimeout(700);
  const fps = await page.evaluate(async () => {
    const start = Number(document.documentElement.dataset.frames);
    const t = performance.now();
    await new Promise((r) => setTimeout(r, 1500));
    return ((Number(document.documentElement.dataset.frames) - start) / (performance.now() - t)) * 1000;
  });
  await page.screenshot({ path: `${out}/${name.replace(':', '-')}.png` });
  console.log(name, `${fps.toFixed(0)} fps`);
}
await browser.close();
