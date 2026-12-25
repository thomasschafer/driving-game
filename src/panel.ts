import { type Group, GROUP_NAMES, type Level, LEVELS, levelsOf, preset } from './quality';
import { CAMERAS, defaults, HIGHEST, LOWEST, type Settings } from './settings';

const LABELS: Record<Group, string> = { car: 'Your car', textures: 'Textures', shadows: 'Shadows', reflections: 'Reflections', scenery: 'Scenery detail', crowds: 'Cars and people', effects: 'Lighting effects' };
const title = (word: string) => word[0]!.toUpperCase() + word.slice(1);

export interface PanelActions {
  /** Changes that show straight away. */
  readonly live: (settings: Settings) => void;
  /** Changes that need the game to load again. */
  readonly reload: (settings: Settings) => void;
}

/** The settings, opened with the cog. */
export class SettingsPanel {
  private readonly dialog: HTMLDialogElement;
  private readonly picks = new Map<Group, HTMLSelectElement>();
  private readonly overall: HTMLSelectElement;
  private readonly apply: HTMLButtonElement;
  private draft: Settings;

  constructor(private current: Settings, private readonly actions: PanelActions) {
    this.draft = current;
    const dialog = document.getElementById('settings');
    const cog = document.getElementById('cog');
    if (!(dialog instanceof HTMLDialogElement) || !cog) throw new Error('The settings are missing from the page');
    this.dialog = dialog;
    cog.addEventListener('click', () => this.open());
    // A press outside it closes it, as people expect on a phone.
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) dialog.close();
    });
    // Driving keys mustn't reach the game from here.
    dialog.addEventListener('keydown', (e) => e.stopPropagation());

    const form = document.createElement('div');
    form.className = 'rows';
    this.overall = this.select(form, 'Graphics', [...LEVELS, 'custom'], (level) => {
      if (level !== 'custom') this.change({ levels: preset(level as Level) });
    });
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = String(LOWEST);
    slider.max = String(Math.max(1, Math.min(HIGHEST, devicePixelRatio)));
    slider.step = '0.05';
    const size = document.createElement('output');
    const described = () => {
      size.textContent = `${Math.round(innerWidth * Number(slider.value))} × ${Math.round(innerHeight * Number(slider.value))}`;
    };
    slider.addEventListener('input', described);
    slider.addEventListener('change', () => this.change({ resolution: Number(slider.value) }));
    this.row(form, 'Resolution', slider, size);
    const adaptive = this.tick(form, 'Lower it when the game is slow', (on) => this.change({ adaptive: on }));
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = 'More graphics settings';
    details.append(summary);
    form.append(details);
    for (const group of GROUP_NAMES) this.picks.set(group, this.select(details, LABELS[group], levelsOf(group), (level) => this.change({ levels: { ...this.draft.levels, [group]: level as Level } })));
    const camera = this.select(form, 'Camera height', Object.keys(CAMERAS), (name) => this.change({ camera: name as Settings['camera'] }));
    const speed = this.tick(form, 'Show the frame rate', (on) => this.change({ showSpeed: on }));

    this.apply = document.createElement('button');
    this.apply.textContent = 'Reload to apply';
    this.apply.className = 'main';
    this.apply.addEventListener('click', () => this.actions.reload(this.draft));
    const reset = document.createElement('button');
    reset.textContent = 'Defaults';
    reset.addEventListener('click', () => this.change(defaults()));
    const close = document.createElement('button');
    close.textContent = 'Close';
    close.addEventListener('click', () => dialog.close());
    const buttons = document.createElement('div');
    buttons.className = 'buttons';
    buttons.append(reset, close, this.apply);
    const heading = document.createElement('h2');
    heading.textContent = 'Settings';
    const body = document.createElement('div');
    body.className = 'body';
    body.append(heading, form, buttons);
    dialog.replaceChildren(body);

    this.show = () => {
      const { levels, resolution } = this.draft;
      this.overall.value = LEVELS.find((level) => GROUP_NAMES.every((g) => preset(level)[g] === levels[g])) ?? 'custom';
      for (const [group, pick] of this.picks) pick.value = levels[group];
      slider.value = String(resolution);
      described();
      adaptive.checked = this.draft.adaptive;
      camera.value = this.draft.camera;
      speed.checked = this.draft.showSpeed;
      this.apply.hidden = GROUP_NAMES.every((g) => levels[g] === this.current.levels[g]);
    };
    cog.hidden = false;
  }

  private readonly show: () => void;

  private open(): void {
    this.draft = this.current;
    this.show();
    this.dialog.showModal();
  }

  private change(part: Partial<Settings>): void {
    this.draft = { ...this.draft, ...part };
    // Everything but the levels can change as the game runs.
    this.current = { ...this.draft, levels: this.current.levels };
    this.actions.live(this.current);
    this.show();
  }

  private row(to: HTMLElement, label: string, ...controls: HTMLElement[]): void {
    const row = document.createElement('label');
    const text = document.createElement('span');
    text.textContent = label;
    row.append(text, ...controls);
    to.append(row);
  }

  private select(to: HTMLElement, label: string, options: readonly string[], chosen: (value: string) => void): HTMLSelectElement {
    const select = document.createElement('select');
    for (const value of options) select.add(new Option(title(value), value, false, false));
    const custom = [...select.options].find((o) => o.value === 'custom');
    if (custom) custom.disabled = true;
    select.addEventListener('change', () => chosen(select.value));
    this.row(to, label, select);
    return select;
  }

  private tick(to: HTMLElement, label: string, chosen: (on: boolean) => void): HTMLInputElement {
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.addEventListener('change', () => chosen(box.checked));
    this.row(to, label, box);
    return box;
  }
}
