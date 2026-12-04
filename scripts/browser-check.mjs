// Browser smoke test: loads the built app in headless Chromium with WebGPU enabled, waits for
// the status line to leave "正在初始化…", then captures a screenshot and the status text.
//
//   pnpm build && pnpm exec vite preview --port 4173 &   # then:
//   node scripts/browser-check.mjs [url] [outPng]
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { resolve } from "node:path";

const url = process.argv[2] ?? "http://localhost:4173/";
const outPng = resolve(process.argv[3] ?? "out/browser.png");
const port = 9333;
const chrome = `${homedir()}/Library/Caches/ms-playwright/chromium-1248/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing`;

const child = spawn(chrome, [
  "--headless=new", "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
  "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--use-angle=metal", "--use-webgpu-adapter=default",
  `--remote-debugging-port=${port}`, "--window-size=1280,720", "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });
let stderr = "";
child.stderr.on("data", (chunk) => { stderr += chunk; });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function targets() {
  for (let i = 0; i < 50; i++) {
    try { const res = await fetch(`http://127.0.0.1:${port}/json`); return await res.json(); } catch { await sleep(200); }
  }
  throw new Error("Chrome never exposed the debugging port");
}

try {
  const page = (await targets()).find((t) => t.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((ok, fail) => { ws.onopen = ok; ws.onerror = fail; });
  let id = 0; const pending = new Map();
  ws.onmessage = (ev) => { const msg = JSON.parse(ev.data); if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); } };
  const send = (method, params = {}) => new Promise((ok) => { const myId = ++id; pending.set(myId, ok); ws.send(JSON.stringify({ id: myId, method, params })); });
  const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true })).result?.result?.value;

  await send("Page.enable");
  await send("Page.navigate", { url });
  let status = "";
  for (let i = 0; i < 40; i++) {
    await sleep(250);
    status = await evaluate("document.querySelector('#status')?.textContent ?? ''");
    if (status && !status.includes("正在初始化")) break;
  }
  const info = await evaluate(`(() => { const c = document.querySelector('canvas'); return JSON.stringify({ gpu: !!navigator.gpu, canvas: [c.width, c.height], status: document.querySelector('#status').textContent, error: document.querySelector('#status').classList.contains('error') }); })()`);
  mkdirSync(resolve(outPng, ".."), { recursive: true });
  console.log(info);
  for (const waitMs of [2500, 4500]) { // let some rain fall, capture twice
    await sleep(waitMs);
    const shot = await send("Page.captureScreenshot", { format: "png" });
    const file = outPng.replace(/\.png$/, `-${waitMs}.png`);
    writeFileSync(file, Buffer.from(shot.result.data, "base64"));
    console.log(`screenshot: ${file}`);
  }
  ws.close();
} finally {
  child.kill("SIGKILL");
  const gpuLines = stderr.split("\n").filter((l) => /webgpu|adapter|metal|dawn/i.test(l)).slice(0, 5);
  if (gpuLines.length) console.log("chrome log:", gpuLines.join("\n  "));
}
