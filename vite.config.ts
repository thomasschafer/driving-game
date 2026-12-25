import { createHash } from 'node:crypto';
import { appendFileSync, createReadStream, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { extname, join, relative, resolve, sep } from 'node:path';
import { promisify } from 'node:util';
import { brotliCompress, constants } from 'node:zlib';
import { defineConfig, type Plugin } from 'vite';

const PUBLIC = 'public/assets';

const fingerprint = (path: string): string => createHash('sha256').update(readFileSync(path)).digest('base64url').slice(0, 16);

/**
 * The game's files: their sizes, so that the loading bar knows the total before anything has downloaded, and fingerprints of
 * their contents, which go into their addresses so that a browser never mixes this build with files kept from another.
 */
function assetList(): Record<string, readonly [size: number, version: string]> {
  const files = readdirSync(PUBLIC, { recursive: true, withFileTypes: true }).filter((f) => f.isFile()).map((f) => join(f.parentPath, f.name));
  return Object.fromEntries(files.map((path) => [relative(PUBLIC, path), [statSync(path).size, fingerprint(path)]]));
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

/** What the game downloads, and whether compressing it is worthwhile: images already are. */
const KINDS: Readonly<Record<string, { readonly type: string; readonly compress: boolean }>> = {
  '.glb': { type: 'model/gltf-binary', compress: true },
  '.bin': { type: 'application/octet-stream', compress: true },
  '.json': { type: 'application/json', compress: true },
  '.js': { type: 'text/javascript', compress: true },
  '.css': { type: 'text/css', compress: true },
  '.webp': { type: 'image/webp', compress: false },
  '.png': { type: 'image/png', compress: false },
};

/**
 * Serves the built assets compressed, which nearly halves the models. Browsers keep each version of a file for good, and a
 * page that asks for a version that has since been replaced is told that it's gone.
 */
function lightDownloads(): Plugin {
  let folder = '';
  return {
    name: 'light-downloads',
    configResolved(config) {
      folder = resolve(config.root, config.build.outDir, 'assets');
    },
    async closeBundle() {
      const files = readdirSync(folder, { recursive: true, withFileTypes: true }).filter((f) => f.isFile() && KINDS[extname(f.name)]?.compress);
      await Promise.all(files.map(async (f) => {
        const path = join(f.parentPath, f.name);
        const small = await promisify(brotliCompress)(readFileSync(path), { params: { [constants.BROTLI_PARAM_QUALITY]: 9, [constants.BROTLI_PARAM_LGWIN]: 24 } });
        writeFileSync(`${path}.br`, small);
      }));
    },
    configurePreviewServer(server) {
      const tags = new Map<string, { readonly changed: number; readonly tag: string }>();
      const tagOf = (path: string, changed: number): string => {
        const known = tags.get(path);
        if (known?.changed === changed) return known.tag;
        const tag = fingerprint(path);
        tags.set(path, { changed, tag });
        return tag;
      };
      server.middlewares.use('/assets', (req, res, next) => {
        if (req.method !== 'GET' && req.method !== 'HEAD') return next();
        const url = new URL(req.url ?? '/', 'http://localhost');
        const plain = resolve(folder, `.${decodeURI(url.pathname)}`);
        const kind = KINDS[extname(plain)];
        if (!kind || !plain.startsWith(folder + sep)) return next();
        const small = kind.compress && /\bbr\b/.test(String(req.headers['accept-encoding'] ?? ''));
        const path = small ? `${plain}.br` : plain;
        const stats = statSync(path, { throwIfNoEntry: false });
        if (!stats?.isFile()) return next();
        const wanted = url.searchParams.get('version');
        if (wanted !== null && wanted !== tagOf(plain, statSync(plain).mtimeMs)) {
          res.statusCode = 410;
          res.setHeader('Cache-Control', 'no-store');
          return res.end();
        }
        const tag = `"${tagOf(path, stats.mtimeMs)}"`;
        res.setHeader('ETag', tag);
        res.setHeader('Cache-Control', wanted === null ? 'no-cache' : 'max-age=31536000, immutable');
        res.setHeader('Vary', 'Accept-Encoding');
        if (req.headers['if-none-match'] === tag) {
          res.statusCode = 304;
          return res.end();
        }
        res.setHeader('Content-Type', kind.type);
        res.setHeader('Content-Length', stats.size);
        if (small) res.setHeader('Content-Encoding', 'br');
        if (req.method === 'HEAD') return res.end();
        createReadStream(path).on('error', (error) => res.destroy(error)).pipe(res);
      });
    },
  };
}

/** While developing, the list of files is made afresh each time the game loads, as builds change them at any time. */
function freshList(): Plugin {
  return {
    name: 'fresh-list',
    configureServer(server) {
      server.middlewares.use('/asset-list.json', (_req, res) => {
        res.setHeader('Content-Type', 'application/json');
        res.setHeader('Cache-Control', 'no-store');
        res.end(JSON.stringify(assetList()));
      });
    },
  };
}

export default defineConfig(({ command }) => ({
  // Worktrees share node_modules, where this would otherwise go, and would spoil each other's.
  cacheDir: 'out/vite',
  plugins: [clientLog(), lightDownloads(), freshList()],
  define: { __ASSETS__: command === 'build' ? JSON.stringify(assetList()) : 'undefined' },
  // Lets `tailscale serve` pass requests on under the machine's tailnet name.
  preview: { host: '127.0.0.1', allowedHosts: ['.ts.net'] },
}));
