// Screenshots of the running game from fixed viewpoints: node tools/shot.mjs OUTDIR [view,view...] [WIDTHxHEIGHT]
// Needs `npm run dev`. Also prints console errors and the average frame time.
import { chromium } from 'playwright';

export const VIEWS = {
  spawn: null, pepperpot: '-140,-20,188', east: '-60,-13,8', kings: '105,-4,188', bridge: '215,80,235', costa: '-20,-6,188', church: '-215,-40,40',
};
const [out = 'shots', list = 'spawn', size = '1280x720'] = process.argv.slice(2);
const [width, height] = size.split('x').map(Number);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && console.log(m.type(), m.text().slice(0, 400)));
page.on('pageerror', (e) => console.log('pageerror', e.message.slice(0, 400)));
for (const name of list.split(',')) {
  if (!(name in VIEWS) && !/^-?\d/.test(name)) throw new Error(`Unknown view ${name}`);
  const at = VIEWS[name] ?? (/^-?\d/.test(name) ? name.replaceAll('_', ',') : null);
  await page.goto(`http://localhost:5173/?still&ratio=1${at ? `&at=${at}` : ''}`);
  await page.waitForFunction(() => Number(document.documentElement.dataset.frames) > 40 || !document.getElementById('message').hidden && !/Loading/.test(document.getElementById('message').textContent), null, { timeout: 90000 });
  const fps = await page.evaluate(async () => {
    const start = Number(document.documentElement.dataset.frames);
    const t = performance.now();
    await new Promise((r) => setTimeout(r, 1500));
    return ((Number(document.documentElement.dataset.frames) - start) / (performance.now() - t)) * 1000;
  });
  await page.screenshot({ path: `${out}/${name}.png` });
  console.log(name, `${fps.toFixed(0)} fps`);
}
await browser.close();
