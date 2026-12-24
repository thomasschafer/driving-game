import { appendFileSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

const PUBLIC = 'public/assets';

/** Sizes of the game's files, so that the loading bar knows the total before anything has downloaded. */
function assetSizes(): Record<string, number> {
  const files = readdirSync(PUBLIC, { recursive: true, withFileTypes: true }).filter((f) => f.isFile());
  return Object.fromEntries(files.map((f) => [relative(PUBLIC, join(f.parentPath, f.name)), statSync(join(f.parentPath, f.name)).size]));
}

/** Writes what browsers report to out/client.log, for debugging on devices that aren't to hand. Only in `npm run serve`. */
function clientLog(): Plugin {
  return {
    name: 'client-log',
    configurePreviewServer(server) {
      mkdirSync('out', { recursive: true });
      server.middlewares.use('/client-log', (req, res) => {
        let body = '';
        req.on('data', (chunk: Buffer) => {
          if (body.length < 20_000) body += chunk.toString();
        });
        req.on('end', () => {
          appendFileSync('out/client.log', `${new Date().toISOString()} ${JSON.stringify(body)}\n`);
          res.statusCode = 204;
          res.end();
        });
      });
    },
  };
}

export default defineConfig({
  plugins: [clientLog()],
  define: { __ASSET_SIZES__: JSON.stringify(assetSizes()) },
  // Lets `tailscale serve` pass requests on under the machine's tailnet name.
  preview: { host: '127.0.0.1', allowedHosts: ['.ts.net'] },
});
