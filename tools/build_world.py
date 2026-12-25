"""
Build the world: public/assets/world, as a file of heights, a file of facts and a model for every 256 m tile, with what's shared.

build_world.py [--tiles I,J ...] [--near ROAD_NAME ...] [--draft] [--force] [--jobs N] [--minutes N]

Tiles that haven't changed since they were last built, nor the code that builds them, are skipped. --draft gives them rough,
blotchy light in a fraction of the time. Another run without it brings them up to final light. With --minutes, no tile is
started after that long, so that others get a turn at the machine: run it again to carry on.
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "world")]
import plan

WORLD = ROOT / "public" / "assets" / "world"
DRAFT, FINAL = 16, 144        # Rays from each point.
# Code that no tile depends on.
APART = ("people.py", "traffic_data.py", "plan.py", "far.py", "shared.py", "map_data.py", "check.py")


def work(job):
    """Build one tile from its file, unless it's up to date. Runs in a process of its own."""
    (i, j), code, rays, force = job
    cut = plan.OUT / f"{i}_{j}.pkl"
    record = plan.OUT / f"{i}_{j}.json"
    key = plan.digest(code.encode(), cut)
    known = json.loads(record.read_text()) if record.exists() else {}
    if not force and known.get("key") == key and known.get("rays", 0) >= rays and all((WORLD / f"{i}_{j}.{kind}").exists() for kind in ("glb", "bin", "json")):
        return (i, j), known, False
    import tile
    started = time.time()
    atlases, signs = pickle.loads((plan.OUT / "atlases.pkl").read_bytes())
    plan.use_atlases(atlases)
    made = tile.build(pickle.loads(cut.read_bytes()), atlases, signs, WORLD, rays)
    made |= dict(key=key, rays=rays, seconds=round(time.time() - started, 1))
    record.write_text(json.dumps(made))
    return (i, j), made, True


def cut_out(whole, key):
    """Write what each tile needs, if the plan has changed."""
    stamp = plan.OUT / "cut.key"
    if stamp.exists() and stamp.read_text() == key:
        return
    (plan.OUT / "atlases.pkl").write_bytes(pickle.dumps((whole.atlases, whole.signs), 5))
    for i, j in whole.tiles:
        (plan.OUT / f"{i}_{j}.pkl").write_bytes(pickle.dumps(whole.window(i, j), 5))
    stamp.write_text(key)


def chosen(whole, args):
    if args.tiles:
        wanted = [tuple(map(int, t.split(","))) for t in args.tiles]
        if missing := set(wanted) - set(whole.tiles):
            raise SystemExit(f"no road goes through {sorted(missing)}")
        return wanted
    if args.near:
        lines = [s.line for s in whole.streets if s.name in args.near] + [line for name, line in whole.layout.lines.items() if name in args.near]
        if not lines:
            raise SystemExit(f"no street is called {args.near}")
        return [t for t in whole.tiles if any(plan.tile_box(*t).buffer(60).intersects(line) for line in lines)]
    # The busiest first, so that a build stopped part way has done the most good.
    homes = Counter((int(b["poly"][0][0] // plan.TILE), int(b["poly"][0][1] // plan.TILE)) for b in whole.world["buildings"])
    return sorted(whole.tiles, key=lambda t: (not plan.tile_box(*t).intersects(whole.layout.driven), -homes[t], t))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiles", nargs="+"), parser.add_argument("--near", nargs="+")
    parser.add_argument("--draft", action="store_true"), parser.add_argument("--force", action="store_true")
    parser.add_argument("--jobs", type=int, default=7), parser.add_argument("--minutes", type=float, default=1e9)
    args = parser.parse_args()
    started = time.time()
    WORLD.mkdir(parents=True, exist_ok=True)
    whole, key = plan.load(args.jobs)
    cut_out(whole, key)
    wanted = chosen(whole, args)
    code = plan.digest(*sorted(p for p in plan.HERE.glob("*.py") if p.name not in APART), ROOT / "tools" / "glb.py", ROOT / "tools" / "optimise.mjs")
    rays, built, broken, late = DRAFT if args.draft else FINAL, 0, 0, 0
    print(f"building {len(wanted)} tiles", flush=True)
    def jobs():
        for t in wanted:
            if time.time() - started > args.minutes * 60:
                nonlocal late
                late += 1
                continue
            yield t, code, rays, args.force
    # A process for a few tiles at a time, as the tracer never gives back all of its memory.
    with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=6) as pool:
        # The pool takes jobs as fast as it's given them, so hold back until one is wanted.
        waiting = []
        source = jobs()
        def top_up():
            while len(waiting) < args.jobs and (job := next(source, None)) is not None:
                waiting.append(pool.apply_async(work, (job,)))
        top_up()
        while waiting:
            ready = next((w for w in waiting if w.ready()), None)
            if ready is None:
                time.sleep(.05)
                continue
            waiting.remove(ready)
            try:
                t, made, fresh = ready.get()
            except Exception:
                # The other tiles can still be built, so say what went wrong and carry on.
                traceback.print_exc()
                broken += 1
                top_up()
                continue
            built += fresh
            if fresh:
                print(f"{t[0]},{t[1]}: {made['triangles']} triangles, {made['draws']} draws, {made['bytes'] / 1e6:.2f} MB, {made['seconds']} s", flush=True)
            top_up()
    print(f"{built} tiles built, {len(wanted) - built - broken - late} already up to date, {broken} failed, {late} left for later, in {(time.time() - started) / 60:.1f} minutes")
    import shared
    shared.write(whole, WORLD)
    if broken:
        raise SystemExit(f"{broken} tiles failed")
    if late:
        sys.exit(3)


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
