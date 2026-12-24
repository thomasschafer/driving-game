// Drive the real game with key presses and report what happened: node tools/drive.mjs START_METRES 'ArrowUp:4,ArrowUp+ArrowLeft:1,ArrowDown:2' [OUT.png]
import { chromium } from 'playwright';

const [at, script, out] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1512, height: 850 }, deviceScaleFactor: 2 });
page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?s=${at}${process.env.ROAD ? `&road=${process.env.ROAD}` : ""}`);
await page.waitForFunction(() => Number(document.documentElement.dataset.frames) > 60, null, { timeout: 90000 });
await page.evaluate(() => {
  window.times = [];
  let last = performance.now();
  const tick = () => { const n = performance.now(); window.times.push(n - last); last = n; requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
});
for (const part of script.split(',')) {
  const [keys, seconds] = part.split(':');
  for (const k of keys.split('+')) if (k !== 'none') await page.keyboard.down(k);
  await page.waitForTimeout(Number(seconds) * 1000);
  const state = await page.evaluate(() => { const v = window.game.vehicle; return { x: v.x, y: v.y, mph: v.forward * 2.237, pitch: v.pitch * 57.3, roll: v.roll * 57.3, impact: v.impact }; });
  console.log(part, Object.entries(state).map(([k, v]) => `${k} ${v.toFixed(1)}`).join(', '));
  if (out && part === script.split(',').at(-1)) await page.screenshot({ path: out });
  for (const k of keys.split('+')) if (k !== 'none') await page.keyboard.up(k);
}
const t = (await page.evaluate(() => window.times)).sort((a, b) => a - b);
console.log(`frame ms: median ${t[t.length >> 1].toFixed(1)}, 95th ${t[Math.floor(t.length * 0.95)].toFixed(1)}, worst ${t.at(-1).toFixed(1)} over ${t.length} frames`);
await browser.close();
