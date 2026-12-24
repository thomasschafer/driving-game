// Evaluate an expression inside the running game (as `game`): node tools/eval.mjs METRES 'expression'
// QUALITY=low and ROAD=farncombe choose those.
import { chromium } from 'playwright';

const [at, code] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && console.log(m.type(), m.text().slice(0, 600)));
await page.goto(`http://localhost:${process.env.PORT ?? 5173}/?still&ratio=1&quality=${process.env.QUALITY ?? 'high'}${process.env.ROAD ? `&road=${process.env.ROAD}` : ''}&s=${at}`);
await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 90000 });
console.log(JSON.stringify(await page.evaluate(`(() => { const game = window.game; return (${code}); })()`), null, 1));
await browser.close();
