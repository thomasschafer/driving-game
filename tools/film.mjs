// Frames of real driving at exact intervals, to judge movement: node tools/film.mjs OUTDIR METRES 'keys:seconds,...' FROM COUNT [EVERY] [WxH]
// The game's clock only moves when told to, a sixtieth of a second for each frame it draws, so slow screenshots don't matter.
// It saves COUNT frames, EVERY sixtieths of a second apart (2 unless given), starting FROM seconds into the script.
// PORT, ROAD, QUALITY and RUN work as in look.mjs.
import { mkdirSync } from 'node:fs';
import { chromium } from 'playwright';

const [out, at, script, from, count, every = '2', size = '1512x850'] = process.argv.slice(2);
if (!count) throw new Error("Usage: film.mjs OUTDIR METRES 'keys:seconds,...' FROM COUNT [EVERY] [WxH]");
const [width, height] = size.split('x').map(Number);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
await page.addInitScript(() => {
  const real = performance.now.bind(performance);
  window.clock = { held: undefined };
  performance.now = () => window.clock.held ?? real();
});
const { PORT = 5173, ROAD, QUALITY, RUN } = process.env;
await page.goto(`http://localhost:${PORT}/?ratio=1&traffic=0&s=${at}${ROAD ? `&road=${ROAD}` : ''}${QUALITY ? `&quality=${QUALITY}` : ''}`);
await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 90000 });
await page.waitForTimeout(1000);
await page.evaluate(() => {
  for (const id of ['hud', 'help', 'credits', 'map', 'cog']) document.getElementById(id).style.display = 'none';
  window.clock.held = performance.now();
});
if (RUN) await page.evaluate(RUN);
const advance = (frames) => page.evaluate((n) => new Promise((done) => {
  const drawn = () => Number(document.documentElement.dataset.frames);
  let seen = drawn();
  let left = n;
  window.clock.held += 1000 / 60;
  const look = () => {
    if (drawn() > seen) {
      seen = drawn();
      if (--left === 0) return done();
      window.clock.held += 1000 / 60;
    }
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}), frames);

const start = Math.round(Number(from) * 60);
const saved = Array.from({ length: Number(count) }, (_, i) => start + i * Number(every));
let frame = 0;
for (const part of script.split(',')) {
  const [keys, seconds] = part.split(':');
  const held = keys.split('+').filter((k) => k !== 'none');
  for (const k of held) await page.keyboard.down(k);
  const end = frame + Math.round(Number(seconds) * 60);
  while (frame < end) {
    const next = Math.min(end, saved.find((f) => f > frame) ?? end);
    await advance(next - frame);
    frame = next;
    if (saved.includes(frame)) await page.screenshot({ path: `${out}/${String(saved.indexOf(frame)).padStart(3, '0')}.png` });
  }
  for (const k of held) await page.keyboard.up(k);
}
await browser.close();
