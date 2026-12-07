// Asks the worker for a cut-out. Gives null when the device or the photo cannot manage it.
let worker, n = 0; const jobs = new Map();
function start() {
  if (worker) return worker;
  worker = new Worker(new URL("./cut.worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => { jobs.get(data.id)?.(data.cut ? data : null); jobs.delete(data.id); if (data.error) console.warn("VIX cut-out:", data.error); };
  worker.onerror = (e) => { e.preventDefault?.(); for (const done of jobs.values()) done(null); jobs.clear(); };
  return worker;
}
export function warm() { try { start().postMessage({ warm: true }); } catch { /* the photo is then shown whole */ } }
export async function cutOut(canvas) {
  try {
    const k = Math.min(1, 1000 / Math.max(canvas.width, canvas.height));
    const img = await createImageBitmap(canvas, { resizeWidth: Math.round(canvas.width * k), resizeHeight: Math.round(canvas.height * k), resizeQuality: "high" });
    const id = ++n, w = start(), r = await new Promise((ok) => { jobs.set(id, ok); setTimeout(() => ok(null), 40000); w.postMessage({ id, img }, [img]); });
    if (!r) return null;
    return { cut: r.cut, box: { x: r.box.x / k, y: r.box.y / k, w: r.box.w / k, h: r.box.h / k } };
  } catch { return null; }
}
