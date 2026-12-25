import { appendFileSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

const PUBLIC = 'public/assets';

/** Sizes of the game's files, so that the loading bar knows the total before anything has downloaded. */
function assetSizes(): Record<string, number> {
  const files = readdirSync(PUBLIC, { recursive: true, withFileTypes: true }).filter((f) => f.isFile());
  return Object.fromEntries(files.map((f) => [relative(PUBLIC, join(f.parentPath, f.name)), statSync(join(f.parentPath, f.name)).size]));
}

const LOG = 'out/client.log';
const LONGEST_REPORT = 4_000;
const LARGEST_LOG = 5_000_000;

/**
 * Writes what browsers report to out/client.log, for debugging on devices that aren't to hand. Only builds made by
 * `npm run serve` and tools/publish.sh send anything. It takes short reports from the game's own page and nothing else.
 */
function clientLog(): Plugin {
  return {
    name: 'client-log',
    configurePreviewServer(server) {
      mkdirSync('out', { recursive: true });
      server.middlewares.use('/client-log', (req, res) => {
        const refuse = (status: number) => {
          res.statusCode = status;
          res.end();
        };
        if (req.method !== 'POST') return refuse(405);
        const site = req.headers['sec-fetch-site'];
        if (site !== undefined && site !== 'same-origin') return refuse(403);
        const chunks: Buffer[] = [];
        let size = 0;
        req.on('data', (chunk: Buffer) => {
          size += chunk.length;
          if (size > LONGEST_REPORT) {
            refuse(413);
            req.destroy();
          } else chunks.push(chunk);
        });
        req.on('error', (error) => console.warn('client-log:', error.message));
        req.on('end', () => {
          try {
            if ((statSync(LOG, { throwIfNoEntry: false })?.size ?? 0) > LARGEST_LOG) return refuse(507);
            appendFileSync(LOG, `${new Date().toISOString()} ${JSON.stringify(Buffer.concat(chunks).toString())}\n`);
            refuse(204);
          } catch (error) {
            console.error('client-log:', error);
            refuse(500);
          }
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
