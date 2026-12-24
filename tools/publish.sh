#!/bin/sh
# Check the game properly, then update the copy that `npm run serve` is serving. A failure leaves that copy alone.
set -e
cd "$(dirname "$0")/.."
npx tsc --noEmit
npx vitest run > out/test.log 2>&1 || { tail -30 out/test.log; exit 1; }
VITE_CLIENT_LOG=1 npx vite build --outDir out/next --emptyOutDir > out/build.log 2>&1 || { tail -30 out/build.log; exit 1; }
# Vite expects one preview server per project; this short-lived second one is on purpose, on its own port and folder.
npx vite preview --outDir out/next --port 8797 --strictPort --bypass-lock > out/preview.log 2>&1 &
server=$!
trap 'kill $server' EXIT
sleep 2
node tools/phone.mjs http://127.0.0.1:8797/ shots
rsync -a --delete out/next/ dist/
echo published
