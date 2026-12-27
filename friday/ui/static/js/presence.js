// The assistant's presence: a warm light behind reeded glass. The ribs refract the light, and the light
// follows the real microphone level. It draws only while something is moving.

import { reducedMotion } from "./core.js";

const STATIONS = 33;

export class Presence {
  constructor(el) {
    this.el = el;
    this.canvas = el.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.scene = document.createElement("canvas");
    this.sceneCtx = this.scene.getContext("2d");
    this.amps = new Float32Array(STATIONS);
    this.history = new Float32Array(STATIONS);
    this.state = "idle";
    this.level = 0;
    this.frame = 0;
    this.readColors();
    new ResizeObserver(() => this.resize()).observe(el);
    document.addEventListener("visibilitychange", () => this.wake());
  }

  readColors() {
    const css = getComputedStyle(document.documentElement);
    const read = (name) => css.getPropertyValue(name).trim();
    this.colors = { pane: read("--pane"), core: read("--light-core"), body: read("--light-body"), rim: read("--rib-rim"), shade: read("--rib-shade"), rimFade: read("--rib-rim-fade"), shadeFade: read("--rib-shade-fade") };
    const glow = document.createElement("canvas");
    glow.width = glow.height = 128;
    const g = glow.getContext("2d");
    const gradient = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    gradient.addColorStop(0, this.colors.core);
    gradient.addColorStop(0.3, this.colors.body);
    gradient.addColorStop(1, read("--light-fade"));
    g.fillStyle = gradient;
    g.fillRect(0, 0, 128, 128);
    this.glow = glow;
    this.wake();
  }

  resize() {
    const scale = Math.min(devicePixelRatio || 1, 2);
    const { clientWidth: w, clientHeight: h } = this.el;
    if (!w || !h) return;
    this.w = w;
    this.h = h;
    this.canvas.width = Math.round(w * scale);
    this.canvas.height = Math.round(h * scale);
    this.scene.width = Math.round(w / 2);
    this.scene.height = Math.round(h / 2);
    this.ctx.setTransform(scale, 0, 0, scale, 0, 0);
    this.draw();
    this.wake();
  }

  set(state, level = 0) {
    this.level = level;
    if (state !== this.state) {
      this.state = state;
      this.el.dataset.state = state;
      this.since = performance.now();
    }
    this.wake();
  }

  wake() {
    if (!this.frame && !document.hidden) this.frame = requestAnimationFrame((t) => this.tick(t));
  }

  /** Target brightness of one station. x runs from -1 to 1 across the glass. */
  target(i, t) {
    const x = (i / (STATIONS - 1)) * 2 - 1;
    const mound = Math.exp(-((x / 0.42) ** 2));
    const still = reducedMotion.matches;
    switch (this.state) {
      case "listening":
        return 0.14 + 0.1 * mound + 0.95 * (still ? this.level * mound : this.history[Math.abs(i - (STATIONS >> 1))]);
      case "thinking":
        return still ? 0.3 + 0.2 * mound : 0.12 + 0.62 * Math.exp(-(((x - 0.82 * Math.sin(t * 2.1)) / 0.24) ** 2));
      case "speaking":
        if (still) return 0.25 + 0.55 * mound;
        return 0.16 + (0.35 + 0.3 * Math.sin(t * 5.3 + x * 4) + 0.22 * Math.sin(t * 8.7 - x * 7)) * Math.exp(-((x / 0.7) ** 2));
      case "off":
        return 0.05 + 0.08 * mound;
      default:
        return 0.08 + 0.56 * mound;
    }
  }

  tick(now) {
    this.frame = 0;
    const t = now / 1000;
    this.history.copyWithin(1, 0);
    this.history[0] += (this.level - this.history[0]) * 0.5;
    let moving = 0;
    for (let i = 0; i < STATIONS; i += 1) {
      const delta = this.target(i, t) - this.amps[i];
      this.amps[i] += delta * 0.16;
      moving = Math.max(moving, Math.abs(delta));
    }
    this.draw();
    const lively = !reducedMotion.matches && (this.state === "thinking" || this.state === "speaking" || this.state === "listening");
    if (lively || moving > 0.004) this.wake();
  }

  draw() {
    const { ctx, w, h, scene, sceneCtx: s, colors } = this;
    if (!w || !scene.width) return;
    s.globalCompositeOperation = "source-over";
    s.fillStyle = colors.pane;
    s.fillRect(0, 0, scene.width, scene.height);
    const step = scene.width / (STATIONS - 1);
    const glowWidth = step * 7;
    for (let i = 0; i < STATIONS; i += 1) {
      const amp = Math.max(0, this.amps[i]);
      const height = scene.height * (0.15 + amp * 1.5);
      s.globalAlpha = Math.min(1, 0.06 + amp * 0.62);
      s.drawImage(this.glow, i * step - glowWidth / 2, (scene.height - height) / 2, glowWidth, height);
    }
    s.globalAlpha = 1;

    // Each rib is a cylinder lens: it shows a wider slice of the scene, mirrored and squeezed.
    const ribs = Math.max(7, Math.round(w / (h > 90 ? 20 : 9)));
    const rib = w / ribs;
    const slice = scene.width / ribs * 3.4;
    for (let i = 0; i < ribs; i += 1) {
      const center = ((i + 0.5) / ribs) * scene.width;
      const from = Math.max(0, Math.min(scene.width - slice, center - slice / 2));
      ctx.save();
      ctx.translate((i + 1) * rib, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(scene, from, 0, slice, scene.height, -0.5, 0, rib + 1, h);
      ctx.restore();
    }
    for (let i = 0; i < ribs; i += 1) {
      const x = i * rib;
      const shade = ctx.createLinearGradient(x, 0, x + rib, 0);
      shade.addColorStop(0, colors.rim);
      shade.addColorStop(0.22, colors.rimFade);
      shade.addColorStop(0.62, colors.shadeFade);
      shade.addColorStop(1, colors.shade);
      ctx.fillStyle = shade;
      ctx.fillRect(x, 0, rib + 0.5, h);
    }
  }
}
