#!/bin/sh
# Make a worktree that's ready to run and build in: tools/worktree.sh BRANCH. It branches from main, shares the raw data and
# node_modules, and has its own copy of the built files.
set -e
main=$(cd "$(dirname "$0")/.." && pwd)
branch=${1:?usage: worktree.sh BRANCH}
tree=$HOME/.herdr/worktrees/driving-game/$(echo "$branch" | tr / -)
git -C "$main" worktree add -b "$branch" "$tree" main
for shared in refs node_modules assets-src data/lidar data/osm; do
  ln -s "$main/$shared" "$tree/$shared"
done
mkdir -p "$tree/public" "$tree/out" "$tree/shots"
cp -Rc "$main/public/assets" "$tree/public/assets"
echo "$tree"
