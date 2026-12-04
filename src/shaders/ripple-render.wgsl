// Water shading — the final pass. Turns the height field into a lit surface.
//
// Reads the ping-pong pair's "read" texture (the freshest state) with a linear sampler, so
// slopes stay smooth even though the simulation runs at half resolution. Lighting is:
//
//   refracted pool floor  +  sky reflection (Fresnel)  +  sun highlight  +  splash foam
//
// Rings become visible because the slope tilts the normal: the reflected sky gets brighter
// or darker and the specular highlight breaks up — that is what reads as "water".

struct Params {
  texel: vec2f,       // 1 / sim size
  slopeScale: f32,    // height -> slope exaggeration (visual only)
  time: f32,          // seconds, for the slow ambient drift
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var state: texture_2d<f32>;
@group(0) @binding(2) var stateSampler: sampler;

fn height(uv: vec2f) -> f32 {
  return textureSampleLevel(state, stateSampler, uv, 0.0).r;
}

// Cheap value noise for the faint ambient texture between drops.
fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

fn valueNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2f(1.0, 0.0));
  let c = hash21(i + vec2f(0.0, 1.0));
  let d = hash21(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fn sky(dir: vec3f) -> vec3f {
  // Overcast dusk: pale near the horizon, deep blue overhead, one soft sun glow.
  let up = smoothstep(-0.15, 0.95, dir.y);
  var c = mix(vec3f(0.42, 0.46, 0.52), vec3f(0.05, 0.09, 0.17), up);
  let sun = pow(max(dot(dir, normalize(vec3f(-0.45, 0.75, 0.35))), 0.0), 48.0);
  c += vec3f(1.0, 0.90, 0.75) * sun * 0.7;
  return c;
}

@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let t = params.texel;

  // Central differences on linear-filtered heights.
  let here = textureSampleLevel(state, stateSampler, uv, 0.0);
  let hL = height(uv - vec2f(t.x, 0.0));
  let hR = height(uv + vec2f(t.x, 0.0));
  let hU = height(uv - vec2f(0.0, t.y));
  let hD = height(uv + vec2f(0.0, t.y));
  var slope = vec2f(hR - hL, hD - hU) * 0.5 * params.slopeScale;

  // Barely-there ambient chop so the surface never looks like glass.
  let drift = vec2f(params.time * 0.03, params.time * -0.02);
  let nA = valueNoise(uv * 90.0 + drift);
  let nB = valueNoise(uv * 90.0 + vec2f(7.3, 2.1) - drift);
  slope += (vec2f(nA, nB) - 0.5) * 0.035;

  // Screen x -> world x, screen y (down) -> world z (toward the viewer), y up.
  let n = normalize(vec3f(-slope.x, 1.0, -slope.y));
  let viewDir = normalize(vec3f(0.0, 0.55, 0.83));      // surface -> camera
  let lightDir = normalize(vec3f(-0.45, 0.75, 0.35));   // surface -> sun

  // Pool floor seen through the water, displaced by the slope (refraction).
  let floorUv = uv + n.xz * 0.07;
  let tiles = floorUv * vec2f(10.0 * (t.y / t.x), 10.0); // t.y / t.x = width / height, so tiles are square
  let cell = fract(tiles);
  let edgeDist = min(min(cell.x, 1.0 - cell.x), min(cell.y, 1.0 - cell.y));
  let grout = 1.0 - smoothstep(0.0, 0.03, edgeDist);
  let checkerIdx = floor(tiles.x) + floor(tiles.y);
  let checker = checkerIdx - 2.0 * floor(checkerIdx * 0.5); // x mod 2, defined for negatives too
  var floorColor = mix(vec3f(0.045, 0.14, 0.16), vec3f(0.055, 0.16, 0.18), checker);
  floorColor = mix(floorColor, vec3f(0.02, 0.07, 0.09), grout);
  // Light falloff with distance from the centre keeps the edges quiet.
  let floorFade = 1.0 - smoothstep(0.35, 1.1, length(uv - 0.5) * 1.6);
  let body = mix(vec3f(0.010, 0.035, 0.06), floorColor, 0.42 * floorFade);

  // Reflection.
  let toEye = -viewDir;
  let reflected = reflect(toEye, n);
  let cosTheta = max(dot(n, viewDir), 0.0);
  let fresnel = 0.02 + 0.98 * pow(1.0 - cosTheta, 5.0);
  let reflectWeight = clamp(fresnel * 4.5, 0.0, 1.0);
  let skyColor = sky(reflected);

  // Sun highlight: one tight glint plus a wider sheen.
  let align = max(dot(reflected, lightDir), 0.0);
  let glint = pow(align, 400.0) * 1.0;
  let sheen = pow(align, 32.0) * 0.06;

  var color = mix(body, skyColor, reflectWeight);
  color += vec3f(1.0, 0.95, 0.85) * (glint + sheen);

  // Fresh drops: a short-lived bright rim where the water was just hit (b decays ~10 steps).
  let rim = smoothstep(0.45, 0.9, here.b) * (1.0 - smoothstep(0.9, 1.0, here.b));
  color += vec3f(0.85, 0.92, 0.95) * rim * 0.12;

  // Troughs read slightly darker, crests slightly lighter.
  color *= 1.0 + here.r * 0.06;

  // Vignette, mild tone map, gamma.
  let vignette = 1.0 - smoothstep(0.35, 1.0, length(uv - 0.5) * 1.25);
  color *= mix(0.4, 1.0, vignette);
  color = color / (color + 0.85);
  color = pow(color, vec3f(1.0 / 2.2));

  return vec4f(color, 1.0);
}
