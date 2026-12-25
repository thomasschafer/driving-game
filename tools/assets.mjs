// The built game files in public/assets are too big for git, so they're downloads of the GitHub release "assets", and assets.lock
// says which one goes with each commit.
//   node tools/assets.mjs load [--force]   fetch the ones this commit needs
//   node tools/assets.mjs save             upload the ones in public/assets, and update assets.lock to be committed (needs gh)
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const FOLDER = join(ROOT, 'public', 'assets');
const LOCK = join(ROOT, 'assets.lock');
/** The contents that were last loaded or saved here, to tell whether anything has been built since. */
const KNOWN = join(ROOT, 'out', 'assets.known');
const REPO = 'thomasschafer/driving-game';
const RELEASE = 'assets';

const sha256 = (data) => createHash('sha256').update(data).digest('hex');

/** A fingerprint of every file's path and contents, or undefined without any files. */
function contents() {
  if (!existsSync(FOLDER)) return undefined;
  const files = readdirSync(FOLDER, { recursive: true, withFileTypes: true }).filter((f) => f.isFile() && f.name !== '.DS_Store').map((f) => join(f.parentPath, f.name)).sort();
  if (!files.length) return undefined;
  return sha256(files.map((f) => `${relative(FOLDER, f)} ${sha256(readFileSync(f))}\n`).join(''));
}

function remember(fingerprint) {
  mkdirSync(dirname(KNOWN), { recursive: true });
  writeFileSync(KNOWN, fingerprint);
}

async function load(force) {
  const lock = JSON.parse(readFileSync(LOCK, 'utf8'));
  const now = contents();
  if (now === lock.contents) {
    remember(now);
    return console.log('public/assets is up to date');
  }
  const known = existsSync(KNOWN) ? readFileSync(KNOWN, 'utf8') : undefined;
  if (now !== undefined && now !== known && !force) throw new Error('public/assets has files that were built here and never saved. Save them, or pass --force to replace them.');
  console.log(`Downloading ${lock.file} (${(lock.size / 1e6).toFixed(0)} MB)`);
  const response = await fetch(`https://github.com/${REPO}/releases/download/${RELEASE}/${lock.file}`);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText} for ${lock.file}`);
  const data = Buffer.from(await response.arrayBuffer());
  if (sha256(data) !== lock.sha256) throw new Error(`${lock.file} isn't the file that assets.lock describes`);
  mkdirSync(join(ROOT, 'out'), { recursive: true });
  const work = mkdtempSync(join(ROOT, 'out', 'assets-'));
  try {
    writeFileSync(join(work, 'assets.tar.gz'), data);
    mkdirSync(join(work, 'assets'));
    execFileSync('tar', ['-xzf', join(work, 'assets.tar.gz'), '-C', join(work, 'assets')]);
    rmSync(FOLDER, { recursive: true, force: true });
    mkdirSync(dirname(FOLDER), { recursive: true });
    renameSync(join(work, 'assets'), FOLDER);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
  if (contents() !== lock.contents) throw new Error('public/assets came out different from what assets.lock describes');
  remember(lock.contents);
  console.log('public/assets is ready');
}

function save() {
  const now = contents();
  if (now === undefined) throw new Error('There is nothing in public/assets');
  if (existsSync(LOCK) && JSON.parse(readFileSync(LOCK, 'utf8')).contents === now) return console.log('assets.lock already describes these files');
  const work = mkdtempSync(join(ROOT, 'out', 'assets-'));
  try {
    const file = `assets-${now.slice(0, 16)}.tar.gz`;
    const path = join(work, file);
    // Without the owner's name or macOS's extra files.
    execFileSync('tar', ['--uid', '0', '--gid', '0', '--uname', '', '--gname', '', '--exclude', '.DS_Store', '--no-mac-metadata', '--no-xattrs', '-czf', path, '-C', FOLDER, '.']);
    execFileSync('gh', ['release', 'upload', RELEASE, path, '--repo', REPO, '--clobber'], { stdio: 'inherit' });
    writeFileSync(LOCK, `${JSON.stringify({ file, size: statSync(path).size, sha256: sha256(readFileSync(path)), contents: now }, null, 2)}\n`);
    remember(now);
    console.log(`Saved ${file} (${(statSync(path).size / 1e6).toFixed(0)} MB). Commit assets.lock.`);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

const [command, option] = process.argv.slice(2);
if (command === 'load') await load(option === '--force');
else if (command === 'save') save();
else throw new Error('Usage: assets.mjs load [--force] | save');
