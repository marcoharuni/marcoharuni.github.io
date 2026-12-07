// Cuts the product out of its photo on this device. The photo is never uploaded for this step.
import * as ort from "./lib/ort.wasm.min.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./lib/", import.meta.url).href;
const S = 320;
let model;
const load = () => (model ??= ort.InferenceSession.create(new URL("./lib/u2netp.onnx", import.meta.url).href, { executionProviders: ["wasm"] }));
const canvas = (w, h) => { const c = new OffscreenCanvas(w, h); return [c, c.getContext("2d", { willReadFrequently: true })]; };

async function look(img, x, y, w, h) {
  const net = await load(), [, g] = canvas(S, S);
  g.imageSmoothingQuality = "high"; g.drawImage(img, x, y, w, h, 0, 0, S, S);
  const p = g.getImageData(0, 0, S, S).data, t = new Float32Array(3 * S * S), M = [0.485, 0.456, 0.406], D = [0.229, 0.224, 0.225];
  let max = 1; for (let i = 0; i < p.length; i += 4) max = Math.max(max, p[i], p[i + 1], p[i + 2]);
  for (let i = 0; i < S * S; i++) for (let k = 0; k < 3; k++) t[k * S * S + i] = (p[i * 4 + k] / max - M[k]) / D[k];
  const o = (await net.run({ [net.inputNames[0]]: new ort.Tensor("float32", t, [1, 3, S, S]) }))[net.outputNames[0]].data;
  let lo = 1, hi = 0; for (const n of o) { lo = Math.min(lo, n); hi = Math.max(hi, n); }
  return Float32Array.from(o, (n) => (n - lo) / (hi - lo + 1e-6));
}
// Drop small loose pieces: keep every part at least 8% as large as the biggest one.
function tidy(m) {
  const id = new Int32Array(S * S), size = [0], q = new Int32Array(S * S);
  for (let s = 0; s < S * S; s++) {
    if (id[s] || m[s] < 0.3) continue;
    const n = size.length; let a = 0, b = 0; q[b++] = s; id[s] = n;
    while (a < b) { const i = q[a++], x = i % S; for (const j of [x ? i - 1 : -1, x < S - 1 ? i + 1 : -1, i - S, i + S]) if (j >= 0 && j < S * S && !id[j] && m[j] >= 0.3) { id[j] = n; q[b++] = j; } }
    size.push(b);
  }
  const big = Math.max(...size);
  for (let i = 0; i < S * S; i++) if (id[i] ? size[id[i]] < big * 0.08 : m[i] > 0.05) m[i] = 0;
  return m;
}
function bounds(m, w, h, level) {
  let x0 = w, y0 = h, x1 = 0, y1 = 0, n = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x] > level) { n++; x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1); y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1); }
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0, part: n / (w * h) };
}
function blur(a, w, h, r) {
  const o = new Float32Array(a.length), t = new Float32Array(a.length);
  for (let y = 0; y < h; y++) { let s = 0, n = 0; for (let x = -r; x < w; x++) { if (x + r < w) { s += a[y * w + x + r]; n++; } if (x - r - 1 >= 0) { s -= a[y * w + x - r - 1]; n--; } if (x >= 0) t[y * w + x] = s / n; } }
  for (let x = 0; x < w; x++) { let s = 0, n = 0; for (let y = -r; y < h; y++) { if (y + r < h) { s += t[(y + r) * w + x]; n++; } if (y - r - 1 >= 0) { s -= t[(y - r - 1) * w + x]; n--; } if (y >= 0) o[y * w + x] = s / n; } }
  return o;
}
// Guided filter: pull the soft edge of the mask onto the real edges in the photo.
function sharpen(grey, m, w, h) {
  const r = 6, b = (f) => blur(f, w, h, r), by = (f) => Float32Array.from(grey, (g, i) => f(g, i));
  const I = b(grey), P = b(m), IP = b(by((g, i) => g * m[i])), II = b(by((g) => g * g));
  const A = new Float32Array(m.length), B = new Float32Array(m.length);
  for (let i = 0; i < m.length; i++) { A[i] = (IP[i] - I[i] * P[i]) / (II[i] - I[i] * I[i] + 1e-3); B[i] = P[i] - A[i] * I[i]; }
  const a = b(A), c = b(B);
  return by((g, i) => Math.min(1, Math.max(0, (a[i] * g + c[i] - 0.24) / 0.52)));
}

self.onmessage = async ({ data }) => {
  if (data.warm) { load().catch(() => {}); return; }
  try {
    const img = data.img, w = img.width, h = img.height;
    const first = tidy(await look(img, 0, 0, w, h)), f = bounds(first, S, S, 0.5);
    if (f.part < 0.02) throw new Error("nothing found");
    const px = f.w * 0.12, py = f.h * 0.08, X0 = Math.max(0, f.x - px) / S * w, Y0 = Math.max(0, f.y - py) / S * h, X1 = Math.min(S, f.x + f.w + px) / S * w, Y1 = Math.min(S, f.y + f.h + py) / S * h;
    const second = tidy(await look(img, X0, Y0, X1 - X0, Y1 - Y0));
    const [c, g] = canvas(w, h), [sc, sg] = canvas(S, S), id = sg.createImageData(S, S);
    for (let i = 0; i < S * S; i++) { id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = second[i] * 255; id.data[i * 4 + 3] = 255; }
    sg.putImageData(id, 0, 0); g.fillStyle = "#000"; g.fillRect(0, 0, w, h); g.imageSmoothingQuality = "high"; g.drawImage(sc, X0, Y0, X1 - X0, Y1 - Y0);
    const md = g.getImageData(0, 0, w, h).data, m = new Float32Array(w * h); for (let i = 0; i < m.length; i++) m[i] = md[i * 4] / 255;
    g.drawImage(img, 0, 0); const d = g.getImageData(0, 0, w, h), grey = new Float32Array(w * h);
    for (let i = 0; i < m.length; i++) grey[i] = (d.data[i * 4] * 0.3 + d.data[i * 4 + 1] * 0.59 + d.data[i * 4 + 2] * 0.11) / 255;
    const a = sharpen(grey, m, w, h); for (let i = 0; i < a.length; i++) d.data[i * 4 + 3] = a[i] * 255;
    g.putImageData(d, 0, 0);
    const box = bounds(a, w, h, 0.4), bit = c.transferToImageBitmap();
    if (box.part < 0.03 || box.part > 0.86 || box.h < h * 0.2) throw new Error("not clear");
    self.postMessage({ id: data.id, cut: bit, box }, [bit]);
  } catch (e) { self.postMessage({ id: data.id, error: String(e?.message || e) }); }
};
