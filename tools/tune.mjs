// Compare looks from one viewpoint: node tools/tune.mjs OUTDIR METRES 'eye' 'target' LENS 'name=code' 'name=code' ...
// Each code runs in the page with `game` in scope, on top of the last. ROAD and PORT work as in look.mjs.
import { chromium } from 'playwright';

const [out, at, eye, target, fov, ...looks] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 900, height: 620 } });
page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?still&ratio=1${process.env.ROAD ? `&road=${process.env.ROAD}` : ''}&s=${at}&eye=${eye}&target=${target}&fov=${fov}`);
await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 90000 });
await page.evaluate(() => { for (const id of ['hud', 'help', 'credits', 'map', 'cog']) document.getElementById(id).style.display = 'none'; });
for (const look of looks) {
  const cut = look.indexOf('=');
  await page.evaluate(`(() => { const game = window.game; ${look.slice(cut + 1)}; })()`);
  await page.waitForTimeout(2600);
  await page.screenshot({ path: `${out}/${look.slice(0, cut)}.png` });
}
await browser.close();
