// Play the game as a phone would, by touch: node tools/phone.mjs URL OUTDIR. Emulates the screen and input, not the phone's GPU.
import { chromium } from 'playwright';

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
for (const [name, viewport] of [['landscape', { width: 914, height: 411 }], ['portrait', { width: 411, height: 800 }]]) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: 2.6, isMobile: true, hasTouch: true });
  const page = await context.newPage();
  page.on('console', (m) => {
    if (m.type() !== 'error') return;
    console.log('error', m.text().slice(0, 400));
    process.exitCode = 1;
  });
  let bytes = 0;
  page.on('response', (r) => (bytes += Number(r.headers()['content-length'] ?? 0)));
  await page.goto(url);
  await page.waitForFunction(() => Number(document.documentElement.dataset.frames) > 60, null, { timeout: 90000 });
  const cdp = await context.newCDPSession(page);
  const box = async (id) => { const b = await page.locator(id).boundingBox(); return { x: b.x + b.width / 2, y: b.y + b.height / 2 }; };
  const go = { ...(await box('#go')), id: 1 };
  const thumb = { ...(await box('#knob')), id: 2 };
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [go] });
  await page.waitForTimeout(1500);
  const straight = await page.locator('#speed').textContent();
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [go, thumb] });
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [go, { ...thumb, x: thumb.x + 22 }] });
  await page.waitForTimeout(500);
  await page.screenshot({ path: `${out}/${name}.png` });
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
  const stop = { ...(await box('#stop')), id: 3 };
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [stop] });
  await page.waitForTimeout(700);
  console.log(name, `${straight} mph after 1.5 s, ${await page.locator('#speed').textContent()} mph after braking 0.7 s, ${(bytes / 1e6).toFixed(0)} MB downloaded`);
  await context.close();
}
await browser.close();
