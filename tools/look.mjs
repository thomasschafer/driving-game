// Look at anything from anywhere: node tools/look.mjs OUT.png METRES 'back,side,up' 'ahead,side,up' [lens in degrees] [WxH]
// RUN=code runs it in the page first, where `game` is the running game. ROAD=farncombe chooses a road, QUALITY=low the settings and PORT the server. Both points are metres relative to the car: ahead is positive, side is positive to its left.
import { chromium } from 'playwright';

const [out, at, eye, target, fov = '40', size = '1512x850'] = process.argv.slice(2);
const [width, height] = size.split('x').map(Number);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?still&ratio=${process.env.RATIO ?? 1}${process.env.ROAD ? `&road=${process.env.ROAD}` : ''}${process.env.QUALITY ? `&quality=${process.env.QUALITY}` : ''}&s=${at}&eye=${eye}&target=${target}&fov=${fov}`);
await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 90000 });
await page.waitForTimeout(1500);
if (process.env.RUN) { await page.evaluate(process.env.RUN); await page.waitForTimeout(700); }
await page.evaluate(() => { for (const id of ['hud', 'help', 'credits', 'map', 'cog']) document.getElementById(id).style.display = 'none'; });
await page.screenshot({ path: out });
await browser.close();
