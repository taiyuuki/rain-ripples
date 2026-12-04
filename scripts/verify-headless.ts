// Headless verification for the rain-ripple shaders.
//
//   node scripts/verify-headless.ts
//
// Runs the real ping-pong simulation with `vgpu/node`, reads the height field back after
// each scenario and asserts the physics (propagation, decay, interference, stability), then
// renders two snapshots to PNG so the shading can be inspected without a browser.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { PNG } from "pngjs";
import { effect, frame, init, pingPong, sampler, target } from "vgpu/node";
import type { Effect, Gpu, PingPongTargets } from "vgpu/node";
import { prepareShader } from "@vgpu/wgsl/prepare";

const here = dirname(fileURLToPath(import.meta.url));
const simShader = prepareShader(readFileSync(resolve(here, "../src/shaders/ripple-sim.wgsl"), "utf8"));
const renderShader = prepareShader(readFileSync(resolve(here, "../src/shaders/ripple-render.wgsl"), "utf8"));
const outDir = resolve(here, "../out");
mkdirSync(outDir, { recursive: true });

const MAX_DROPS = 8;
type Drop = [number, number, number, number]; // x, y (uv), radius (sim px), depth

const C2 = 0.5; // wave speed^2 -> the ring advances sqrt(0.5) ~= 0.707 texels per step
const DAMPING = 0.99;
const SPLASH_DECAY = 0.9;

function padDrops(drops: Drop[]): Drop[] {
  const full = drops.slice(0, MAX_DROPS);
  while (full.length < MAX_DROPS) full.push([0, 0, 0, 0]);
  return full;
}

/** One simulation world: a ping-pong pair plus the sim effect, driven like the app does. */
class RippleField {
  readonly size: [number, number];
  readonly state: PingPongTargets;
  private readonly gpu: Gpu;
  private readonly damping: number;
  private readonly sim: Effect;

  constructor(gpu: Gpu, width: number, height: number, damping = DAMPING) {
    this.gpu = gpu;
    this.damping = damping;
    this.size = [width, height];
    this.state = pingPong(gpu, width, height, { format: "rgba16float" });
    this.sim = effect(gpu, simShader, {
      label: "ripple-sim",
      set: {
        params: {
          drops: padDrops([]),
          texel: this.state.read.texelSize,
          c2: C2,
          damping: this.damping,
          splashDecay: SPLASH_DECAY,
          dropCount: 0,
        },
        state: this.state.read,
      },
    });
  }

  /** Runs `steps` ping-pong steps in a single frame; `drops` land during the first step. */
  step(steps: number, drops: Drop[] = []): void {
    frame(this.gpu, (current) => {
      for (let i = 0; i < steps; i++) {
        this.sim.set({
          params: { dropCount: i === 0 ? drops.length : 0, drops: padDrops(drops) },
          state: this.state.read,
        });
        current.pass(this.state.write, this.sim);
        this.state.swap();
      }
    });
  }

  /** Reads the freshest height field (r channel) as a Float32Array of `size` values. */
  async heights(): Promise<Float32Array> {
    const rgba = await this.state.read.color.readFloats({ mipLevel: 0, region: "all" });
    const [w, h] = this.size;
    const out = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) out[i] = rgba[i * 4];
    return out;
  }

  at(field: Float32Array, x: number, y: number): number {
    return field[y * this.size[0] + x];
  }

  /** Max |h| among texels whose distance from (cx, cy) lies in [r0, r1). */
  ringMax(field: Float32Array, cx: number, cy: number, r0: number, r1: number): number {
    let m = 0;
    const [w, h] = this.size;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const d = Math.hypot(x - cx, y - cy);
        if (d >= r0 && d < r1) m = Math.max(m, Math.abs(this.at(field, x, y)));
      }
    }
    return m;
  }

  energy(field: Float32Array): number {
    let e = 0;
    for (let i = 0; i < field.length; i++) e += field[i] * field[i];
    return e;
  }
}

let failures = 0;
function check(name: string, ok: boolean, detail: string): void {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}  ${detail}`);
  if (!ok) failures++;
}
const fmt = (v: number) => v.toExponential(2);

const gpu = await init();

// --- 1. Propagation: a single drop becomes a ring that travels outward. -------------------
{
  const f = new RippleField(gpu, 160, 120);
  const cx = 80, cy = 60, radius = 5, depth = 1;
  f.step(10, [[cx / 160, cy / 120, radius, depth]]);
  const h10 = await f.heights();
  const inner10 = f.ringMax(h10, cx, cy, 0, 12);
  const outer10 = f.ringMax(h10, cx, cy, 25, 40);
  check("ring stays local early", inner10 > outer10 * 20, `max|h| r<12: ${fmt(inner10)}  r 25..40: ${fmt(outer10)}`);

  f.step(30); // 40 steps total -> front near 0.707 * 40 ~= 28 px
  const h40 = await f.heights();
  const ring40 = f.ringMax(h40, cx, cy, 16, 30);
  const center40 = f.ringMax(h40, cx, cy, 0, 6);
  const far40 = f.ringMax(h40, cx, cy, 38, 60);
  check("ring travelled outward", ring40 > center40 * 1.5 && ring40 > far40 * 20,
    `max|h| r 16..30: ${fmt(ring40)}  r<6: ${fmt(center40)}  r 38..60: ${fmt(far40)}`);
}

// --- 2. Decay: damping is applied every step, and rings visibly fade as they spread. -----
{
  // Damping acts on both the h and hPrev terms, so a mode's amplitude shrinks by ~sqrt(d) per
  // step (long waves) up to ~d (short waves). Two runs that differ only in damping must therefore
  // land between (0.99/0.98)^100 and (0.99/0.98)^200 in energy at step 100 — and strictly inside.
  const damped = new RippleField(gpu, 160, 120, 0.99);
  const reference = new RippleField(gpu, 160, 120, 0.98);
  damped.step(100, [[0.5, 0.5, 4, 1]]);
  reference.step(100, [[0.5, 0.5, 4, 1]]);
  const hd = await damped.heights(), hr = await reference.heights();
  let ed = 0, er = 0;
  for (let i = 0; i < hd.length; i++) { ed += hd[i] ** 2; er += hr[i] ** 2; }
  const energyRatio = ed / er;
  const lo = (0.99 / 0.98) ** 100, hi = (0.99 / 0.98) ** 200;
  check("damping applied every step", energyRatio > lo && energyRatio < hi,
    `energy(d=0.99) / energy(d=0.98) at step 100: ${energyRatio.toFixed(3)} (must lie in ${lo.toFixed(2)}..${hi.toFixed(2)})`);

  // Before the ring reaches the border (half-height 120 px -> step ~170), its peak must fade.
  const f = new RippleField(gpu, 320, 240);
  f.step(30, [[0.5, 0.5, 5, 1]]);
  const h30 = await f.heights();
  let m30 = 0; for (let i = 0; i < h30.length; i++) m30 = Math.max(m30, Math.abs(h30[i]));
  f.step(120); // 150
  const h150 = await f.heights();
  let m150 = 0; for (let i = 0; i < h150.length; i++) m150 = Math.max(m150, Math.abs(h150[i]));
  check("ring fades as it spreads", m150 < m30 * 0.8, `peak |h| @30: ${m30.toFixed(3)}  @150: ${m150.toFixed(3)}  ratio ${(m150 / m30).toFixed(3)}`);
}

// --- 3. Interference: two rings superpose where they meet. ------------------------------
{
  const W = 160, H = 120;
  const probe = { x: 80, y: 60 };             // texel centre sits at (80.5, 60.5)
  const gap = 20;                             // px, so both sources are equidistant from the probe
  const a: Drop = [(probe.x + 0.5 - gap) / W, (probe.y + 0.5) / H, 4, 1];
  const b: Drop = [(probe.x + 0.5 + gap) / W, (probe.y + 0.5) / H, 4, 1];
  const bInverted: Drop = [b[0], b[1], b[2], -1];

  const one = new RippleField(gpu, W, H);
  const two = new RippleField(gpu, W, H);
  const twoOpposite = new RippleField(gpu, W, H);
  one.step(1, [a]); two.step(1, [a, b]); twoOpposite.step(1, [a, bInverted]);

  // Rings reach the probe around step gap / 0.707 ~= 28; sample while they cross.
  let minRatio = Infinity, maxRatio = -Infinity, worstCancel = 0, peakOne = 0, peakTwo = 0;
  const series: string[] = [];
  for (let s = 0; s < 45; s++) {
    if (s > 0) { one.step(1); two.step(1); twoOpposite.step(1); }
    const h1 = one.at(await one.heights(), probe.x, probe.y);
    const h2 = two.at(await two.heights(), probe.x, probe.y);
    const ho = twoOpposite.at(await twoOpposite.heights(), probe.x, probe.y);
    if (s >= 20 && s <= 36) {
      series.push(`${s}:${h1.toFixed(3)}/${h2.toFixed(3)}/${ho.toFixed(3)}`);
      if (Math.abs(h1) > 0.02) { minRatio = Math.min(minRatio, h2 / h1); maxRatio = Math.max(maxRatio, h2 / h1); }
      worstCancel = Math.max(worstCancel, Math.abs(ho));
      peakOne = Math.max(peakOne, Math.abs(h1)); peakTwo = Math.max(peakTwo, Math.abs(h2));
    }
  }
  check("constructive interference ~ 2x", minRatio > 1.9 && maxRatio < 2.1,
    `h_two/h_one at probe over steps 20..36: min ${minRatio.toFixed(3)}  max ${maxRatio.toFixed(3)}`);
  check("destructive interference ~ 0x", worstCancel < 0.02,
    `max |h| at probe when the second drop is inverted: ${worstCancel.toFixed(4)} (single drop peaks ${peakOne.toFixed(3)})`);
  console.log(`      peak |h| at probe: one drop ${peakOne.toFixed(4)}, two drops ${peakTwo.toFixed(4)}`);
  console.log(`      step: h_one / h_two / h_opposite  ${series.join("  ")}`);
}

// --- 4. Stability under continuous random rain. -----------------------------------------
{
  const f = new RippleField(gpu, 320, 180);
  let maxAbs = 0, nan = false, maxLate = 0;
  for (let batch = 0; batch < 20; batch++) {
    const drops: Drop[] = [];
    for (let i = 0; i < 4; i++) drops.push([Math.random(), Math.random(), 2 + Math.random() * 3, 0.6 + Math.random()]);
    f.step(15, drops); // 300 steps total with a burst of drops every 15 steps
    const h = await f.heights();
    for (let i = 0; i < h.length; i++) {
      if (!Number.isFinite(h[i])) nan = true;
      maxAbs = Math.max(maxAbs, Math.abs(h[i]));
    }
    if (batch >= 10) for (let i = 0; i < h.length; i++) maxLate = Math.max(maxLate, Math.abs(h[i]));
  }
  check("stable under rain", !nan && maxAbs < 4 && maxLate < maxAbs * 1.5,
    `max|h| steps 0..300: ${maxAbs.toFixed(3)}  steps 150..300: ${maxLate.toFixed(3)}  finite: ${!nan}`);
  f.step(300); // rain stops; the surface must settle
  const settled = await f.heights();
  let maxSettled = 0; for (let i = 0; i < settled.length; i++) maxSettled = Math.max(maxSettled, Math.abs(settled[i]));
  check("surface settles after rain stops", maxSettled < 0.5, `max|h| 300 steps after the last drop: ${maxSettled.toFixed(3)}`);
}

// --- 5. Shading snapshots. ---------------------------------------------------------------
async function renderSnapshot(field: RippleField, name: string, size: readonly [number, number] = [960, 540]): Promise<void> {
  const out = target(gpu, { size });
  const render = effect(gpu, renderShader, {
    label: "ripple-render",
    set: {
      params: { texel: field.state.read.texelSize, slopeScale: 6, time: 1.5 },
      state: field.state.read,
      stateSampler: sampler(gpu, { minFilter: "linear", magFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" }),
    },
  });
  frame(gpu, (current) => current.pass(out, render));
  const rgba = await out.color.read({ mipLevel: 0, region: "all" });
  const png = new PNG({ width: size[0], height: size[1] });
  png.data.set(rgba);
  const file = resolve(outDir, `${name}.png`);
  writeFileSync(file, PNG.sync.write(png));
  console.log(`      wrote ${file}`);
}

{
  const f = new RippleField(gpu, 480, 270);
  f.step(42, [[0.38, 0.5, 7, 1.0], [0.62, 0.5, 7, 1.0]]);
  await renderSnapshot(f, "collision");
}
{
  const f = new RippleField(gpu, 480, 270);
  let seeded = 0;
  for (let batch = 0; batch < 12; batch++) {
    const drops: Drop[] = [];
    const n = 1 + Math.floor(Math.random() * 3);
    for (let i = 0; i < n; i++) {
      const big = Math.random() < 0.2;
      drops.push([0.05 + Math.random() * 0.9, 0.05 + Math.random() * 0.9, big ? 7 : 3.5, big ? 1.2 : 0.7]);
    }
    seeded += drops.length;
    f.step(12, drops);
  }
  console.log(`      rain scene: ${seeded} drops over 144 steps`);
  await renderSnapshot(f, "rain");
}

{
  // Steady state: the app's own rain recipe for 5 simulated seconds (3 substeps x 60 fps),
  // at the resolution the browser run reported, rendered at canvas size.
  const f = new RippleField(gpu, 640, 260);
  let total = 0;
  for (let frameNo = 0; frameNo < 300; frameNo++) {
    const drops: Drop[] = [];
    let n = poisson(6 / 60);
    while (n-- > 0 && drops.length < MAX_DROPS) drops.push(randomDrop(260));
    total += drops.length;
    f.step(3, drops);
  }
  console.log(`      steady state: ${total} drops over 5 s`);
  await renderSnapshot(f, "steady", [1280, 520]);
}

function poisson(lambda: number): number {
  const limit = Math.exp(-lambda);
  let k = 0;
  let p = 1;
  do { k++; p *= Math.random(); } while (p > limit);
  return k - 1;
}
function randomDrop(simHeight: number): Drop {
  const big = Math.random() < 0.12;
  const radius = big ? 0.028 + Math.random() * 0.012 : 0.012 + Math.random() * 0.012;
  const depth = big ? 1.2 + Math.random() * 0.6 : 0.5 + Math.random() * 0.7;
  return [0.04 + Math.random() * 0.92, 0.04 + Math.random() * 0.92, radius * simHeight, depth];
}

gpu.dispose();
console.log(failures === 0 ? "\nAll checks passed." : `\n${failures} check(s) FAILED.`);
process.exit(failures === 0 ? 0 : 1);
