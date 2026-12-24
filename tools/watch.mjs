// Frames over time from the ordinary camera, to judge movement: node tools/watch.mjs OUTDIR METRES 'keys:seconds,...' EVERY_SECONDS
// ROAD and PORT work as in shot.mjs. The keys repeat until the script runs out.
import { chromium } from 'playwright';

const [out, at, script, every] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?s=${at}${process.env.ROAD ? `&road=${process.env.ROAD}` : ''}`);
await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 90000 });
let shot = 0;
for (const part of script.split(',')) {
  const [keys, seconds] = part.split(':');
  const held = keys.split('+').filter((k) => k !== 'none');
  for (const k of held) await page.keyboard.down(k);
  for (let t = 0; t < Number(seconds); t += Number(every)) {
    await page.waitForTimeout(Number(every) * 1000);
    await page.screenshot({ path: `${out}/${String(shot++).padStart(2, '0')}.png` });
  }
  for (const k of held) await page.keyboard.up(k);
}
await browser.close();
