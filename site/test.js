// Four kinds of work, 32 batches each. The GPU writes answers to a buffer; the CPU works them out again and compares every bit.
// The float work only uses whole numbers below 2^24, which float32 holds exactly, so any correct GPU must match the CPU.
const BATCHES = 32, SMALL = 4096, MEM = 262144; // values per batch; MEM is 1 MB
const KINDS = [
  { name: 'integer', colour: 'blue', size: SMALL },
  { name: 'float', colour: 'yellow', size: SMALL },
  { name: 'matrix', colour: 'violet', size: SMALL },
  { name: 'memory', colour: 'green', size: MEM },
];
const NONE = 0xffffffff;

const WGSL = `
struct P { seed: u32, at: u32, mask: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> o: array<u32>;
fn mix(a: u32) -> u32 { var x = a * 0x9E3779B1u; x ^= x >> 15u; x *= 0x85EBCA77u; x ^= x >> 13u; return x; }
fn put(i: u32, v: u32) { o[i] = select(v, v ^ p.mask, i == p.at); }
@compute @workgroup_size(64) fn k0(@builtin(global_invocation_id) g: vec3u) {
  var x = g.x + p.seed;
  for (var r = 0u; r < 64u; r++) { x = mix(x + r); }
  put(g.x, x);
}
@compute @workgroup_size(64) fn k1(@builtin(global_invocation_id) g: vec3u) {
  let s = mix(g.x + p.seed);
  var a = f32(s & 2047u); let b = f32((s >> 11u) & 2047u); let c = f32(s >> 22u);
  var f = 0.0;
  for (var r = 0u; r < 64u; r++) { f = a * b + c + f32(r); a = f - floor(f * 0.00048828125) * 2048.0; }
  put(g.x, bitcast<u32>(f));
}
@compute @workgroup_size(64) fn k2(@builtin(global_invocation_id) g: vec3u) {
  let row = g.x / 64u; let col = g.x % 64u; var f = 0.0;
  for (var k = 0u; k < 64u; k++) { f += f32(mix(p.seed + row * 64u + k) & 255u) * f32(mix(p.seed + 4096u + k * 64u + col) & 255u); }
  put(g.x, bitcast<u32>(f));
}
@compute @workgroup_size(64) fn k3(@builtin(global_invocation_id) g: vec3u) { put(g.x, mix(g.x + p.seed)); }
`;

const mix = a => { let x = Math.imul(a, 0x9E3779B1); x ^= x >>> 15; x = Math.imul(x, 0x85EBCA77); x ^= x >>> 13; return x >>> 0; };
const seedOf = (kind, batch, run) => mix(run * 1009 + kind * 131 + batch) >>> 1;

/** The right answers for one batch, worked out on the CPU. */
function expected(kind, seed) {
  const n = KINDS[kind].size, u = new Uint32Array(n), f = new Float32Array(u.buffer);
  if (kind === 0) for (let i = 0; i < n; i++) { let x = i + seed; for (let r = 0; r < 64; r++) x = mix(x + r); u[i] = x; }
  if (kind === 1) for (let i = 0; i < n; i++) {
    const s = mix(i + seed), b = (s >>> 11) & 2047, c = s >>> 22; let a = s & 2047, v = 0;
    for (let r = 0; r < 64; r++) { v = a * b + c + r; a = v % 2048; }
    f[i] = v;
  }
  if (kind === 2) {
    const A = new Uint8Array(4096), B = new Uint8Array(4096);
    for (let i = 0; i < 4096; i++) { A[i] = mix(seed + i); B[i] = mix(seed + 4096 + i); }
    for (let r = 0; r < 64; r++) for (let c = 0; c < 64; c++) { let v = 0; for (let k = 0; k < 64; k++) v += A[r * 64 + k] * B[k * 64 + c]; f[r * 64 + c] = v; }
  }
  if (kind === 3) for (let i = 0; i < n; i++) u[i] = mix(i + seed);
  return u;
}

async function openGpu() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;
  const device = await adapter.requestDevice();
  const module = device.createShaderModule({ code: WGSL });
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
  const pipes = await Promise.all(KINDS.map((_, k) => device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: 'k' + k } })));
  const { vendor, architecture, description } = adapter.info ?? {};
  return { device, layout, pipes, lost: false, name: description || [vendor, architecture].filter(Boolean).join(' ') || 'your GPU' };
}

/** Starts one batch on the GPU and leaves the answers in GPU memory. */
function start({ device, layout, pipes }, kind, seed, fault) {
  const size = KINDS[kind].size * 4;
  const p = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const o = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  device.queue.writeBuffer(p, 0, new Uint32Array([seed, fault?.at ?? NONE, fault?.mask ?? 0, 0]));
  const e = device.createCommandEncoder(), c = e.beginComputePass();
  c.setPipeline(pipes[kind]);
  c.setBindGroup(0, device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: p } }, { binding: 1, resource: { buffer: o } }] }));
  c.dispatchWorkgroups(KINDS[kind].size / 64);
  c.end();
  device.queue.submit([e.finish()]);
  return { o, p, size };
}

/** Copies a batch back to the CPU and frees it. */
async function finish({ device }, { o, p, size }) {
  const back = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const e = device.createCommandEncoder();
  e.copyBufferToBuffer(o, 0, back, 0, size);
  device.queue.submit([e.finish()]);
  await back.mapAsync(GPUMapMode.READ);
  const got = new Uint32Array(back.getMappedRange().slice(0));
  for (const b of [back, o, p]) b.destroy();
  return got;
}

/**
 * Runs every batch. `fault` ({kind, batch, at, mask}) flips one bit on the GPU itself.
 * Without a GPU the CPU stands in, so the page can still show how a flipped bit is found.
 */
async function runTest(gpu, fault, onCell) {
  const run = Math.random() * 1e6 | 0, wrong = [];
  let checked = 0;
  const hit = (k, b) => fault?.kind === k && fault.batch === b ? fault : null;
  // Memory is all written before any of it is read, so each batch sits there while the other work runs.
  const held = gpu && Array.from({ length: BATCHES }, (_, b) => start(gpu, 3, seedOf(3, b, run), hit(3, b)));
  for (let b = 0; b < BATCHES; b++) {
    KINDS.forEach((_, k) => onCell(k, b, 'now'));
    await Promise.all(KINDS.map(async (_, k) => {
      const seed = seedOf(k, b, run), bad = hit(k, b);
      const job = gpu && (k === 3 ? held[b] : start(gpu, k, seed, bad));
      const want = expected(k, seed);
      const got = gpu ? await finish(gpu, job) : want.slice();
      if (!gpu && bad) got[bad.at] ^= bad.mask;
      let ok = true;
      for (let i = 0; i < want.length; i++) if (want[i] !== got[i]) { ok = false; wrong.push({ kind: k, batch: b, at: i, want: want[i], got: got[i] }); }
      checked += want.length;
      onCell(k, b, ok ? 'ok' : 'bad');
    }));
    // One frame per column, or a short wait when the tab is hidden and frames stop.
    await Promise.race([new Promise(requestAnimationFrame), new Promise(r => setTimeout(r, 60))]);
  }
  return { checked, wrong };
}
