import { defineConfig } from "vite";
import { wgslVitePlugin } from "@vgpu/wgsl/loader-vite";

// `import shader from "./x.wgsl"` becomes a prepared ShaderSource at build time.
export default defineConfig({ plugins: [wgslVitePlugin()] });
