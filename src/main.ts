// Raindrops on water, in two kinds of pass per frame:
//
//   1..N  ripple-sim.wgsl     ping-pong steps of a damped wave equation (reads `read`, writes `write`, swap)
//   N+1   ripple-render.wgsl  shades the freshest height field as water and presents it
//
// Every drop writes into the same height field, so rings that meet interfere (superposition):
// crests stack, a crest and a trough cancel. The ping-pong pair is what carries state between
// steps — each step reads what the previous one wrote.
import { clock, effect, frameLoop, init, pingPong, sampler, surface } from "vgpu";
import type { Effect, FrameLoopHandle, Gpu, Surface } from "vgpu";
import simShader from "./shaders/ripple-sim.wgsl";
import renderShader from "./shaders/ripple-render.wgsl";

/** Must match `array<vec4f, 8>` in ripple-sim.wgsl. */
const MAX_DROPS = 8;
/** Simulation rate in steps per second, independent of the display refresh rate.
 *  Waves travel 0.707 texels per step, so this sets how fast rings spread and fade. */
const STEPS_PER_SECOND = 180;
/** Per-frame step count is clamped to this range (a tab returning from the background must not burst). */
const MIN_STEPS = 1;
const MAX_STEPS = 12;
/** Simulation resolution: canvas size × SIM_SCALE, with the long edge capped. */
const SIM_SCALE = 0.5;
const SIM_MAX_EDGE = 720;

/** (x, y) in uv, radius in sim pixels, depth — the vec4f the sim shader unpacks. */
type Drop = [x: number, y: number, radiusPx: number, depth: number];

const canvas = document.querySelector<HTMLCanvasElement>("#water")!;
const status = document.querySelector<HTMLElement>("#status")!;
const rainInput = document.querySelector<HTMLInputElement>("#rain")!;
const rainOut = documentHTMLOutputElement("#rain-out");
const lifeInput = document.querySelector<HTMLInputElement>("#life")!;
const lifeOut = documentHTMLOutputElement("#life-out");

function documentHTMLOutputElement(id: string): HTMLOutputElement {
  return document.querySelector<HTMLOutputElement>(id)!;
}

const settings = {
  rainPerSecond: Number(rainInput.value),
  damping: dampingFromSlider(Number(lifeInput.value)),
};

/** Slider 0..1 -> per-step damping. 0.99 (default) lets a ring live roughly 1.5 s. */
function dampingFromSlider(t: number): number {
  return 0.965 + 0.032 * t;
}

function lifeLabel(t: number): string {
  return t < 0.25 ? "短" : t < 0.75 ? "中" : "长";
}

function emptyDrops(): Drop[] {
  return Array.from({ length: MAX_DROPS }, () => [0, 0, 0, 0] satisfies Drop);
}

function padDrops(drops: Drop[]): Drop[] {
  const full = drops.slice(0, MAX_DROPS);
  while (full.length < MAX_DROPS) full.push([0, 0, 0, 0]);
  return full;
}

/** Poisson-distributed count for `lambda` expected drops this frame (Knuth; lambda stays small). */
function poisson(lambda: number): number {
  const limit = Math.exp(-lambda);
  let k = 0;
  let p = 1;
  do {
    k++;
    p *= Math.random();
  } while (p > limit);
  return k - 1;
}

/** Sizes are relative to the simulation height so drops look the same at any resolution. */
function randomDrop(simHeight: number): Drop {
  const big = Math.random() < 0.12;
  const radius = big ? 0.028 + Math.random() * 0.012 : 0.012 + Math.random() * 0.012;
  const depth = big ? 1.2 + Math.random() * 0.6 : 0.5 + Math.random() * 0.7;
  return [0.04 + Math.random() * 0.92, 0.04 + Math.random() * 0.92, radius * simHeight, depth];
}

function simSizeFor(width: number, height: number): [number, number] {
  const scale = Math.min(SIM_SCALE, SIM_MAX_EDGE / Math.max(width, height));
  return [Math.max(2, Math.round(width * scale)), Math.max(2, Math.round(height * scale))];
}

let sim: Effect | undefined;
let stop: (() => void) | undefined;

// --- HUD -------------------------------------------------------------------------------

rainInput.addEventListener("input", () => {
  settings.rainPerSecond = Number(rainInput.value);
  rainOut.textContent = `${settings.rainPerSecond} 滴 / 秒`;
});

lifeInput.addEventListener("input", () => {
  const t = Number(lifeInput.value);
  settings.damping = dampingFromSlider(t);
  lifeOut.textContent = lifeLabel(t);
  sim?.set({ params: { damping: settings.damping } });
});

// --- Pointer: click or drag to add drops ----------------------------------------------

const forcedDrops: Drop[] = [];
let dragging = false;
let lastDragDrop = 0;

function pointerDrop(event: PointerEvent, strength: "tap" | "trail", simHeight: number): Drop | null {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width;
  const y = (event.clientY - rect.top) / rect.height;
  if (x < 0 || x > 1 || y < 0 || y > 1) return null;
  return strength === "tap" ? [x, y, 0.03 * simHeight, 1.6] : [x, y, 0.014 * simHeight, 0.9];
}

canvas.addEventListener("pointerdown", (event) => {
  dragging = true;
  canvas.setPointerCapture(event.pointerId);
  const drop = pointerDrop(event, "tap", currentSimHeight);
  if (drop) forcedDrops.push(drop);
});
canvas.addEventListener("pointermove", (event) => {
  if (!dragging) return;
  const now = performance.now();
  if (now - lastDragDrop < 45) return;
  lastDragDrop = now;
  const drop = pointerDrop(event, "trail", currentSimHeight);
  if (drop) forcedDrops.push(drop);
});
const endDrag = (): void => {
  dragging = false;
};
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);

let currentSimHeight = 1;

// --- Boot ------------------------------------------------------------------------------

function showStatus(text: string, isError = false): void {
  status.textContent = text;
  status.classList.toggle("error", isError);
}

async function start(): Promise<() => void> {
  const gpu: Gpu = await init();
  const offError = gpu.onError((error) => showStatus(`GPU 错误：${error.message}`, true));

  const canvasSurface: Surface = surface(gpu, canvas, { dpr: [1, 2] });
  const [simWidth, simHeight] = simSizeFor(canvasSurface.size[0], canvasSurface.size[1]);
  currentSimHeight = simHeight;

  // The ping-pong pair holds (height, previous height, splash) in rgba16float.
  const state = pingPong(gpu, simWidth, simHeight, { format: "rgba16float" });
  const linear = sampler(gpu, { minFilter: "linear", magFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });

  sim = effect(gpu, simShader, {
    label: "ripple-sim",
    set: {
      params: {
        drops: emptyDrops(),
        texel: state.read.texelSize,
        c2: 0.5,
        damping: settings.damping,
        splashDecay: 0.9,
        dropCount: 0,
      },
      state: state.read,
    },
  });

  const render = effect(gpu, renderShader, {
    label: "ripple-render",
    set: {
      params: { texel: state.read.texelSize, slopeScale: 5, time: 0 },
      state: state.read,
      stateSampler: linear,
    },
  });

  function describe(): string {
    return `模拟 ${state.read.size[0]}×${state.read.size[1]} · ${STEPS_PER_SECOND} 步/秒 · 画面 ${canvasSurface.size[0]}×${canvasSurface.size[1]}`;
  }

  // Keep the simulation's aspect ratio in step with the canvas so rings stay circular.
  // Resizing recreates the textures (the field restarts flat); the bindings follow the targets.
  const offResize = canvasSurface.onResize(({ width, height }) => {
    const [w, h] = simSizeFor(width, height);
    if (w === state.read.size[0] && h === state.read.size[1]) return;
    state.read.resize([w, h]);
    state.write.resize([w, h]);
    currentSimHeight = h;
    sim?.set({ params: { texel: state.read.texelSize } });
    render.set({ params: { texel: state.read.texelSize } });
    showStatus(describe());
  });

  // Compile both pipelines before the first frame so the loop never hitches on a pipeline.
  await Promise.all([sim.compile(state.write), render.compile(canvasSurface)]);
  showStatus(describe());

  const time = clock(gpu);
  let stepBudget = 0; // fractional steps carried between frames so 60 Hz and 120 Hz look the same
  const loop: FrameLoopHandle = frameLoop(gpu, (frame) => {
    const dt = Math.min(time.deltaTime, 0.1); // a tab that comes back from the background must not burst
    stepBudget = Math.min(stepBudget + dt * STEPS_PER_SECOND, MAX_STEPS);
    const steps = Math.max(MIN_STEPS, Math.floor(stepBudget));
    stepBudget -= steps;

    const drops = forcedDrops.splice(0, MAX_DROPS);
    let expected = poisson(settings.rainPerSecond * dt);
    while (expected-- > 0 && drops.length < MAX_DROPS) drops.push(randomDrop(currentSimHeight));

    // Passes 1..N: each reads `read`, writes `write`, then the pair swaps.
    for (let step = 0; step < steps; step++) {
      sim!.set({
        params: { dropCount: step === 0 ? drops.length : 0, drops: padDrops(drops) },
        state: state.read,
      });
      frame.pass(state.write, sim!);
      state.swap();
    }

    // Pass N+1: shade the freshest field (now in `read`) onto the canvas.
    render.set({ params: { time: time.time }, state: state.read });
    frame.pass(canvasSurface, render);
  });

  return () => {
    loop.stop();
    offResize();
    offError();
    sim?.dispose();
    render.dispose();
    canvasSurface.dispose();
    gpu.dispose();
  };
}

try {
  stop = await start();
} catch (error) {
  const message = error instanceof Error ? error.message : String(error);
  showStatus(`无法启动：${message}`, true);
  console.error(error);
}

// Vite dev server: tear the loop down before a hot-reloaded module starts a new one.
import.meta.hot?.dispose(() => stop?.());
