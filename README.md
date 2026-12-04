# rain-ripples

雨滴落在水面上、波纹散开并互相干涉的实时模拟，用 [vgpu](https://github.com/vercel-labs/vgpu) 0.6 实现。
每帧是一个多 pass 管线，模拟状态存在一对 ping-pong 纹理里。

```sh
pnpm install
pnpm dev          # http://localhost:5173
pnpm verify       # 无头跑物理检查 + 渲染三张 PNG 到 out/
pnpm typecheck && pnpm build
```

## 管线

| Pass | Shader | 读 | 写 | 作用 |
|---|---|---|---|---|
| 1..N | `src/shaders/ripple-sim.wgsl` | `state.read` | `state.write` → `swap()` | 阻尼波动方程推进一步，并把本帧的雨滴作为平滑凹坑注入 |
| N+1 | `src/shaders/ripple-render.wgsl` | `state.read` | canvas | 由高度场求法线，折射池底 + 天空反射（Fresnel）+ 太阳高光 + 落点水花 |

`state` 是 `pingPong(gpu, w, h, { format: "rgba16float" })` 返回的一对纹理，每步读一张、写另一张、然后交换：

```text
r  高度 h(t)      g  高度 h(t-1)      b  水花能量（落点处衰减）      a  未用
```

推进公式 `next = 2h − h_prev + c²·∇²h`，`c² = 0.5`（显式格式的稳定上限），再乘以阻尼 `d`。
因为每一滴雨都写进同一个高度场，两圈波纹相遇时直接叠加：波峰相加变高，波峰遇波谷抵消——这就是干涉。
模拟以每秒 180 步的固定速率运行（与屏幕刷新率无关），每帧的步数在 1..12 之间。

## 交互

- **雨量**：每秒落雨滴数的期望值（Poisson 过程），0 时无雨。
- **涟漪寿命**：每步阻尼 `0.965 .. 0.997`，默认 `0.99`，一圈波纹大约存活 1.5 s。
- **点击 / 拖动水面**：手动落一滴（按下是一滴大的，拖动是一串小的）。

## 验证

`pnpm verify`（`scripts/verify-headless.ts`）用 `vgpu/node` 在 Metal 上跑同一份 shader，读回高度场并断言：

- 单滴形成向外传播的圆环，传播过程中峰值衰减；
- 阻尼确实逐步生效（两条只差阻尼的轨迹能量比落在理论区间内）；
- **干涉**：对称的两滴雨在探针处的高度恰好是单滴的 2 倍（实测 1.985–2.007），第二滴反号时接近 0（实测 0.0002）；
- 持续随机落雨 300 步后场保持有限，雨停后表面回落；
- 最后渲染 `out/collision.png`、`out/rain.png`、`out/steady.png` 供肉眼检查。

`scripts/browser-check.mjs` 用 Playwright 缓存的无头 Chromium（开启 WebGPU）打开 `vite preview`，
等待状态栏离开「正在初始化」后截两张图到 `out/browser-*.png`。

## 文件

```text
src/main.ts                  管线装配：ping-pong、雨滴生成、指针交互、HUD、resize
src/shaders/ripple-sim.wgsl  模拟 pass
src/shaders/ripple-render.wgsl  着色 pass
scripts/verify-headless.ts   无头物理检查 + 快照
scripts/browser-check.mjs    无头浏览器截图
```
