// Photographs parked cars in the game's own light: node tools/car/studio.mjs OUTDIR car[:wheel[:colour[:dirt]]],... view,... [WxH] [--draft] [--range=N]
// Needs vite on PORT. --draft shows out/parked.glb, which traffic.py writes when it's given names. --range=0 shows the distant version.
import { chromium } from 'playwright';

const VIEWS = {
  side: [[0, -11, 1.0], [0, 0, .74], 17], left: [[0, 11, 1.0], [0, 0, .74], 17], front34: [[5.6, -4.2, 1.55], [.2, 0, .68], 25], rear34: [[-5.6, -4.2, 1.6], [-.2, 0, .68], 25],
  front: [[7.5, 0, 1.1], [0, 0, .74], 17], rear: [[-7.5, 0, 1.2], [0, 0, .74], 17], pass: [[-3.6, -2.5, 1.7], [-.6, -.3, .75], 50], close: [[4.0, -1.9, 1.3], [1.6, -.2, .72], 40],
  tail: [[-3.9, -1.7, 1.35], [-1.6, -.2, .85], 40], door: [[.3, -3.0, 1.5], [.1, 0, .85], 45], top: [[-1, -5, 5.5], [0, 0, .6], 36], far: [[-26, -8, 2], [0, 0, .7], 12],
  leftrear: [[-5.6, 4.2, 1.6], [-.2, 0, .68], 36], leftfront: [[5.6, 4.2, 1.6], [.2, 0, .68], 25],
};
const COLOURS = { white: [.74, .75, .75, 0], black: [.010, .010, .012, 1], grey: [.10, .105, .115, 1], silver: [.40, .42, .44, 1], blue: [.018, .055, .18, 1], red: [.36, .012, .014, 0], green: [.03, .06, .045, 1], cream: [.62, .56, .42, 0] };
const WHEELS = { panel: 'steel', courier: 'van', mpv: 'ten' };
const flags = process.argv.slice(2).filter((a) => a.startsWith('--'));
const [out, list, views = 'rear34,front34,side,rear', size = '900x560'] = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const [width, height] = size.split('x').map(Number);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && console.log(m.type(), m.text().slice(0, 500)));
page.on('pageerror', (e) => console.log('pageerror', e.message.slice(0, 500)));
for (const [i, spec] of list.split(',').entries()) {
  const [type, wheel = WHEELS[type] ?? 'five', colour = Object.keys(COLOURS)[i % 6], dirt = '.35'] = spec.split(':');
  const [r, g, b, metallic] = COLOURS[colour];
  const car = { type, wheel: wheel || 'five', x: 0, y: 0, z: 0, heading: 0, pitch: 0, roll: 0, colour: [r, g, b], metallic: Boolean(metallic), dirt: Number(dirt), plate: i + 3 };
  const range = flags.find((f) => f.startsWith('--range='))?.slice(8) ?? 1;
  await page.goto(`http://localhost:${process.env.PORT ?? 5173}/tools/car/studio.html?cars=${encodeURIComponent(JSON.stringify([car]))}&range=${range}${flags.includes('--draft') ? '&glb=/out' : ''}`);
  await page.waitForFunction(() => window.ready, null, { timeout: 60000 });
  for (const view of views.split(',')) {
    if (!VIEWS[view]) throw new Error(`Unknown view ${view}`);
    await page.evaluate((v) => window.show(...v), VIEWS[view]);
    await page.screenshot({ path: `${out}/${type}-${view}.png` });
  }
}
await browser.close();
