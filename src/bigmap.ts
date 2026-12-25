import type { MapData, OnRoad, Place, RoadMap } from './world/roadmap';

/** Pixels for each metre. */
const [FURTHEST, CLOSEST] = [0.05, 4];
/** Finger movement, in pixels, that's still a tap. */
const TAP = 9;
const ROADS = {
  main: { width: 11, colour: '#f2c46b', edge: '#8a6a2b', from: 0, names: 0.32 },
  street: { width: 7, colour: '#f4f5f7', edge: '#8b95a3', from: 0, names: 0.75 },
  lane: { width: 4, colour: '#cfd5dd', edge: '#7d8794', from: 0.18, names: 1.6 },
} as const;
const PLACES: Record<MapData['places'][number]['kind'], { colour: string; from: number }> = {
  area: { colour: '#ffffff', from: 0 }, station: { colour: '#e2574c', from: 0.12 }, landmark: { colour: '#b07fe0', from: 0.3 }, school: { colour: '#4aa3d8', from: 0.45 }, church: { colour: '#9a8f7a', from: 0.45 }, pub: { colour: '#e08b3e', from: 0.6 },
};

/** The whole map, to look around and choose somewhere to drive. */
export class BigMap {
  private readonly context: CanvasRenderingContext2D;
  private readonly paths: { readonly water: Path2D; readonly green: Path2D; readonly rail: Path2D; readonly roads: Record<keyof typeof ROADS, Path2D> };
  private readonly card = document.createElement('p');
  private readonly go = document.createElement('button');
  private x = 0;
  private y = 0;
  private scale = 0.6;
  private chosen: OnRoad | undefined;
  private readonly fingers = new Map<number, { x: number; y: number }>();
  private moved = 0;
  private due = false;

  constructor(private readonly dialog: HTMLDialogElement, private readonly map: RoadMap, private readonly car: () => Place, jump: (to: OnRoad) => void) {
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Could not draw the map');
    this.context = context;
    const { data } = map;
    const trace = (lines: readonly (readonly (readonly [number, number])[])[], close = false) => {
      const path = new Path2D();
      for (const line of lines) {
        line.forEach(([x, y], i) => (i ? path.lineTo(x, -y) : path.moveTo(x, -y)));
        if (close) path.closePath();
      }
      return path;
    };
    const roads = (kind: keyof typeof ROADS) => trace(data.roads.filter((r) => r.kind === kind).map((r) => r.line));
    this.paths = { water: trace(data.water, true), green: trace(data.green, true), rail: trace(data.rail), roads: { main: roads('main'), street: roads('street'), lane: roads('lane') } };

    const close = document.createElement('button');
    close.textContent = 'Close';
    close.className = 'close';
    close.addEventListener('click', () => dialog.close());
    this.go.textContent = 'Drive from here';
    this.go.className = 'main';
    this.go.addEventListener('click', () => {
      const to = this.chosen;
      if (!to) return;
      dialog.close();
      jump(to);
    });
    const bar = document.createElement('div');
    bar.className = 'bar';
    bar.append(this.card, this.go);
    dialog.replaceChildren(canvas, close, bar);
    dialog.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.code === 'KeyM') dialog.close();
    });
    this.gestures(canvas);
    addEventListener('resize', () => this.redraw());
  }

  get isOpen(): boolean {
    return this.dialog.open;
  }

  open(): void {
    const { x, y } = this.car();
    Object.assign(this, { x, y, scale: 0.6 });
    this.choose(undefined);
    this.dialog.showModal();
    this.redraw();
  }

  private choose(point: OnRoad | undefined): void {
    this.chosen = point;
    this.go.hidden = !point;
    this.card.textContent = point ? (point.road.name ?? 'Unnamed road') : 'Tap a road to drive from there';
    this.redraw();
  }

  private gestures(canvas: HTMLCanvasElement): void {
    const middle = () => {
      const all = [...this.fingers.values()];
      const [x, y] = [all.reduce((s, f) => s + f.x, 0) / all.length, all.reduce((s, f) => s + f.y, 0) / all.length];
      return { x, y, spread: all.reduce((s, f) => s + Math.hypot(f.x - x, f.y - y), 0) / all.length };
    };
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      if (!this.fingers.size) this.moved = 0;
      this.fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      // Pinching is never a tap.
      if (this.fingers.size > 1) this.moved = Infinity;
    });
    canvas.addEventListener('pointermove', (e) => {
      const finger = this.fingers.get(e.pointerId);
      if (!finger) return;
      const before = middle();
      this.moved += Math.hypot(e.clientX - finger.x, e.clientY - finger.y);
      Object.assign(finger, { x: e.clientX, y: e.clientY });
      const after = middle();
      this.x -= (after.x - before.x) / this.scale;
      this.y += (after.y - before.y) / this.scale;
      if (before.spread > 5 && after.spread > 5) this.zoom(after.spread / before.spread, after.x, after.y);
      this.redraw();
    });
    const lift = (e: PointerEvent) => {
      const tapped = this.fingers.delete(e.pointerId) && !this.fingers.size && this.moved < TAP && e.type === 'pointerup';
      if (!tapped) return;
      const at = this.world(e.clientX, e.clientY);
      this.choose(this.map.nearest(at.x, at.y));
    };
    canvas.addEventListener('pointerup', lift);
    canvas.addEventListener('pointercancel', lift);
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.zoom(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0016)), e.clientX, e.clientY);
      this.redraw();
    }, { passive: false });
  }

  private world(px: number, py: number): { x: number; y: number } {
    return { x: this.x + (px - innerWidth / 2) / this.scale, y: this.y - (py - innerHeight / 2) / this.scale };
  }

  /** Zoom while keeping what's under a point where it is. */
  private zoom(by: number, px: number, py: number): void {
    const before = this.world(px, py);
    this.scale = Math.max(FURTHEST, Math.min(CLOSEST, this.scale * by));
    const after = this.world(px, py);
    this.x += before.x - after.x;
    this.y += before.y - after.y;
  }

  private redraw(): void {
    if (this.due || !this.dialog.open) return;
    this.due = true;
    requestAnimationFrame(() => {
      this.due = false;
      this.draw();
    });
  }

  private draw(): void {
    const { context: c, scale } = this;
    const [w, h, sharp] = [innerWidth, innerHeight, Math.min(devicePixelRatio, 2.5)];
    if (c.canvas.width !== Math.round(w * sharp) || c.canvas.height !== Math.round(h * sharp)) [c.canvas.width, c.canvas.height] = [Math.round(w * sharp), Math.round(h * sharp)];
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = '#2b323b';
    c.fillRect(0, 0, c.canvas.width, c.canvas.height);
    c.setTransform(scale * sharp, 0, 0, scale * sharp, (w / 2 - this.x * scale) * sharp, (h / 2 + this.y * scale) * sharp);
    c.lineCap = c.lineJoin = 'round';
    c.fillStyle = '#33483a';
    c.fill(this.paths.green);
    c.fillStyle = '#35566f';
    c.fill(this.paths.water);
    c.strokeStyle = '#11151a';
    c.lineWidth = Math.max(3, 2 / scale);
    c.stroke(this.paths.rail);
    const kinds = (['lane', 'street', 'main'] as const).filter((kind) => scale >= ROADS[kind].from);
    // Every edge goes under every road, so that junctions join up.
    for (const edge of [true, false]) for (const kind of kinds) {
      const { width, colour, edge: dark } = ROADS[kind];
      c.strokeStyle = edge ? dark : colour;
      c.lineWidth = Math.max(width, (kind === 'main' ? 2.6 : 1.4) / scale) + (edge ? 2 / scale : 0);
      c.stroke(this.paths.roads[kind]);
    }
    c.setTransform(sharp, 0, 0, sharp, 0, 0);
    this.labels();
    const { x, y, heading } = this.car();
    if (this.chosen) this.pin(this.screen(this.chosen.x, this.chosen.y));
    this.arrow(this.screen(x, y), heading);
  }

  private screen(x: number, y: number): { x: number; y: number } {
    return { x: innerWidth / 2 + (x - this.x) * this.scale, y: innerHeight / 2 - (y - this.y) * this.scale };
  }

  private labels(): void {
    const { context: c, scale } = this;
    const taken: { x: number; y: number; w: number; h: number }[] = [];
    const write = (text: string, x: number, y: number, size: number, colour: string, angle: number, bold: boolean): boolean => {
      c.font = `${bold ? 600 : 500} ${size}px system-ui, sans-serif`;
      const long = c.measureText(text).width;
      const [w, h] = [Math.abs(Math.cos(angle)) * long + Math.abs(Math.sin(angle)) * size + 8, Math.abs(Math.sin(angle)) * long + Math.abs(Math.cos(angle)) * size + 8];
      if (x < -w || y < -h || x > innerWidth + w || y > innerHeight + h) return false;
      if (taken.some((t) => Math.abs(t.x - x) < (t.w + w) / 2 && Math.abs(t.y - y) < (t.h + h) / 2)) return false;
      taken.push({ x, y, w, h });
      c.save();
      c.translate(x, y);
      c.rotate(angle);
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.lineWidth = 3.5;
      c.lineJoin = 'round';
      c.strokeStyle = '#1b2027e6';
      c.strokeText(text, 0, 0);
      c.fillStyle = colour;
      c.fillText(text, 0, 0);
      c.restore();
      return true;
    };
    for (const place of this.map.data.places) {
      const { colour, from } = PLACES[place.kind];
      if (scale < from) continue;
      const at = this.screen(place.x, place.y);
      const area = place.kind === 'area';
      if (!write(place.name, at.x, at.y - (area ? 0 : 13), area ? 17 : 12, area ? '#fff' : '#f3e9da', 0, area) || area) continue;
      c.beginPath();
      c.arc(at.x, at.y, 4, 0, 7);
      c.fillStyle = colour;
      c.fill();
    }
    const written = new Map<string, { x: number; y: number }[]>();
    for (const { name, kind, line } of this.map.data.roads) {
      if (!name || scale < ROADS[kind].names) continue;
      const lengths = line.slice(1).map(([x, y], i) => Math.hypot(x - line[i]![0], y - line[i]![1]));
      const longest = lengths.indexOf(Math.max(...lengths));
      const [[ax, ay], [bx, by]] = [line[longest]!, line[longest + 1]!];
      const at = this.screen((ax + bx) / 2, (ay + by) / 2);
      // A road is many pieces, and naming it now and then is enough.
      const others = written.get(name) ?? [];
      if (others.some((o) => Math.hypot(o.x - at.x, o.y - at.y) < 260)) continue;
      let angle = -Math.atan2(by - ay, bx - ax);
      if (Math.cos(angle) < 0) angle += Math.PI;
      if (write(name, at.x, at.y, 12, '#fff', angle, false)) written.set(name, [...others, at]);
    }
  }

  private pin({ x, y }: { x: number; y: number }): void {
    const { context: c } = this;
    c.beginPath();
    c.moveTo(x, y);
    c.bezierCurveTo(x - 4, y - 12, x - 13, y - 17, x - 13, y - 27);
    c.arc(x, y - 27, 13, Math.PI, 0);
    c.bezierCurveTo(x + 13, y - 17, x + 4, y - 12, x, y);
    c.fillStyle = '#e2574c';
    c.strokeStyle = '#fff';
    c.lineWidth = 2;
    c.fill();
    c.stroke();
    c.beginPath();
    c.arc(x, y - 27, 4.5, 0, 7);
    c.fillStyle = '#fff';
    c.fill();
  }

  private arrow({ x, y }: { x: number; y: number }, heading: number): void {
    const { context: c } = this;
    c.save();
    c.translate(x, y);
    c.rotate(Math.PI / 2 - heading);
    c.beginPath();
    c.moveTo(0, -14);
    c.lineTo(9.5, 11);
    c.lineTo(0, 6);
    c.lineTo(-9.5, 11);
    c.closePath();
    c.fillStyle = '#4f9bff';
    c.strokeStyle = '#fff';
    c.lineWidth = 2.5;
    c.lineJoin = 'round';
    c.stroke();
    c.fill();
    c.restore();
  }
}
