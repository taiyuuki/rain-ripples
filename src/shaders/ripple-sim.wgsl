// Ripple simulation — one ping-pong step of a damped 2D wave equation.
//
// This is pass 1..N of the frame. It reads `state` (the "read" half of a ping-pong pair)
// and writes the next state into the pass target (the "write" half). The caller swaps the
// pair after every step, so successive steps alternate between the two textures and each
// step reads what the previous one wrote.
//
// State layout (rgba16float):
//   r  height at step t       h
//   g  height at step t - 1   hPrev
//   b  splash energy          where a drop just landed; decays every step
//   a  unused
//
// Integration: next = 2h - hPrev + c2 * laplacian(h), then damped. With c2 <= 0.5 the
// explicit scheme is stable. Because every drop writes into the same height field, rings
// that meet simply add up — two crests stack, a crest and a trough cancel — which is the
// interference you see when ripples cross.

struct Params {
  drops: array<vec4f, 8>,  // (center.xy in uv, radius in sim pixels, depth) — exactly 8 slots
  texel: vec2f,            // 1 / sim size
  c2: f32,                 // wave speed squared (keep <= 0.5)
  damping: f32,            // amplitude kept per step (0.995 lets a ring live a few seconds)
  splashDecay: f32,        // splash energy kept per step
  dropCount: u32,          // how many of the 8 slots are live this step
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var state: texture_2d<f32>;

// Clamped reads: outside the field the edge value is returned, so the border behaves like
// the rim of a puddle (waves reflect off it) instead of wrapping around.
fn heightAt(p: vec2i) -> f32 {
  let dims = vec2i(textureDimensions(state));
  return textureLoad(state, clamp(p, vec2i(0), dims - vec2i(1)), 0).r;
}

@fragment fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(state));
  let px = vec2i(pos.xy);

  let here = textureLoad(state, px, 0);
  let h = here.r;
  let hPrev = here.g;

  // 5-point Laplacian of the current height.
  let l = heightAt(px + vec2i(-1, 0));
  let r = heightAt(px + vec2i(1, 0));
  let u = heightAt(px + vec2i(0, -1));
  let d = heightAt(px + vec2i(0, 1));
  let laplacian = (l + r + u + d) - 4.0 * h;

  var next = (2.0 * h - hPrev) + params.c2 * laplacian;
  next *= params.damping;

  // Rain: a smooth crater. The displaced water rebounds and radiates a ring.
  // Distances are measured in sim pixels so rings stay circular whatever the aspect ratio.
  let uv = (vec2f(px) + 0.5) * params.texel;
  var splash = here.b * params.splashDecay;
  for (var i = 0u; i < params.dropCount; i = i + 1u) {
    let drop = params.drops[i];
    let offset = (uv - drop.xy) / params.texel;
    let dist = length(offset);
    if (dist < drop.z) {
      let t = dist / drop.z;
      let bump = 1.0 - t * t;
      next -= drop.w * bump * bump;
      splash = max(splash, bump);
    }
  }

  // Keep a pathological value from flooding the field; with c2 <= 0.5 this never triggers.
  next = clamp(next, -8.0, 8.0);
  return vec4f(next, h, splash, 1.0);
}
