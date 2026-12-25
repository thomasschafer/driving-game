// What a frame costs, for comparing builds: node tools/cost.mjs METRES PORT,PORT... [ROUNDS]
// Drives each server's game in turn with the frame rate unlocked, so that times are what the machine needs and not the
// screen's refresh. Taking turns evens out whatever else the machine is doing. ROAD and QUALITY work as in look.mjs.
import { chromium } from 'playwright';

const [at, ports, rounds = '4'] = process.argv.slice(2);
if (!ports) throw new Error('Usage: cost.mjs METRES PORT,PORT... [ROUNDS]');
const args = ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--disable-frame-rate-limit', '--disable-gpu-vsync'];
const times = new Map(ports.split(',').map((port) => [port, []]));
for (let round = 0; round < Number(rounds); round++) {
  for (const [port, all] of times) {
    const browser = await chromium.launch({ channel: 'chrome', headless: true, args });
    const page = await browser.newPage({ viewport: { width: 1512, height: 850 }, deviceScaleFactor: 2 });
    page.on('console', (m) => m.type() === 'error' && console.log('error', m.text().slice(0, 300)));
    await page.goto(`http://localhost:${port}/?still&s=${at}${process.env.ROAD ? `&road=${process.env.ROAD}` : ''}${process.env.QUALITY ? `&quality=${process.env.QUALITY}` : ''}`);
    await page.waitForFunction(() => document.documentElement.dataset.complete === 'yes', null, { timeout: 90000 });
    await page.waitForTimeout(3000);
    all.push(await page.evaluate(async () => {
      const read = () => [Number(document.documentElement.dataset.frames), performance.now()];
      const [from, start] = read();
      await new Promise((done) => setTimeout(done, 5000));
      const [to, end] = read();
      return (end - start) / (to - from);
    }));
    await browser.close();
  }
}
for (const [port, all] of times) {
  const sorted = [...all].sort((a, b) => a - b);
  console.log(`${port}: best ${sorted[0].toFixed(2)} ms a frame, middle ${sorted[sorted.length >> 1].toFixed(2)} (${all.map((t) => t.toFixed(2)).join(', ')})`);
}
