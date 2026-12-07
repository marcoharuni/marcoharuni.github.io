// The week as a small glass city. Each tower is one posting time.
// Height: how likely a post there is to do great. Solid or transparent: how sure VIX is.
import { mean } from "./learn.js";
const HALF = 0.37, FRONT = "255,143,192", mix = (a, b, k) => a + (b - a) * k;

export function skyline(el, calm) {
  const c = el.getContext("2d"), now = Array.from({ length: 49 }, () => ({ h: 0.05, e: 0 })), want = now.map((o) => ({ ...o }));
  let days = [], times = [], best = -1, label = "", drops = [], turn = 0, lean = 0, seen = false, going = false, W = 0, H = 0, d = 1;

  function frame(t) {
    const s = Math.min(W / 11.7, H / 8.6), cx = W * 0.497, cy = H - s * 3.1, few = s < 42 * d, a = -0.62 + (calm ? 0 : 0.09 * Math.sin(t / 4200)) + turn * 0.4, sin = Math.sin(a), cos = Math.cos(a);
    const deep = (x, z) => -x * sin + z * cos, P = (x, y, z) => [cx + (x * cos + z * sin) * s, cy + deep(x, z) * s * 0.47 - y * s * 0.88];
    const face = (pts) => { c.beginPath(); pts.forEach(([x, y], k) => (k ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath(); };
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H); c.lineJoin = "round";

    c.font = `500 ${few ? 12 * d : Math.min(18 * d, Math.max(15 * d, s * 0.22))}px Mona, Arial, sans-serif`; c.fillStyle = "#f0c3d8"; c.textBaseline = "middle";
    c.textAlign = "right"; days.forEach((n, k) => { if (few && k % 2) return; const [x, y] = P(k - 3, 0, 3.75); c.fillText(n, x - 2 * d, y + 8 * d); });
    c.textAlign = "left"; times.forEach((n, k) => { if (few && k % 2) return; const [x, y] = P(3.75, 0, 3 - k); c.fillText(n, x + 4 * d, y + 6 * d); });

    const order = [...now.keys()].sort((i, j) => deep(Math.floor(i / 7) - 3, 3 - (i % 7)) - deep(Math.floor(j / 7) - 3, 3 - (j % 7)));
    for (const i of order) {
      const x = Math.floor(i / 7) - 3, z = 3 - (i % 7), o = now[i], top = i === best, rgb = top ? "255,247,251" : FRONT;
      const h = o.h + (calm ? 0 : 0.035 * Math.sin(t / 900 + i * 1.7)), q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => [x + u * HALF, z + v * HALF]);
      const low = q.map(([u, v]) => P(u, 0, v)), high = q.map(([u, v]) => P(u, h, v)), e = top ? 1 : o.e;
      c.strokeStyle = `rgba(255,220,236,${0.26 + 0.5 * e})`; c.lineWidth = d;
      [[0, -1], [1, 0], [0, 1], [-1, 0]].forEach(([nx, nz], k) => {
        if (deep(nx, nz) <= 0.02) return;
        const m = (k + 1) % 4, g = c.createLinearGradient(0, high[k][1], 0, low[k][1]), power = (nx ? 1 : 0.68) * (top ? 0.95 : 0.12 + 0.6 * e);
        g.addColorStop(0, `rgba(${rgb},${power})`); g.addColorStop(1, `rgba(${rgb},${power * 0.22})`);
        face([high[k], high[m], low[m], low[k]]); c.fillStyle = g; c.fill(); c.stroke();
      });
      face(high); c.save(); if (top) { c.shadowColor = "#ff8fc0"; c.shadowBlur = 46 * d; }
      c.fillStyle = `rgba(${rgb},${top ? 1 : 0.2 + 0.72 * e})`; c.fill(); c.restore(); c.stroke();
    }
    drops = drops.filter((b) => {
      const k = (t - b.t) / 360; if (k >= 1) { now[b.i].h += 0.22; return false; }
      if (k < 0) return true;
      const x = Math.floor(b.i / 7) - 3, z = 3 - (b.i % 7), y = mix(6.4, now[b.i].h, k * k), p = P(x, y, z), p2 = P(x, y + 0.9 * k + 0.1, z), g = c.createLinearGradient(0, p2[1], 0, p[1]);
      g.addColorStop(0, "#fff0"); g.addColorStop(1, "#fff"); c.strokeStyle = g; c.lineWidth = 3 * d; c.beginPath(); c.moveTo(...p2); c.lineTo(...p); c.stroke(); c.fillStyle = "#fff"; c.beginPath(); c.arc(p[0], p[1], 5 * d, 0, 7); c.fill();
      return true;
    });
    if (best >= 0 && label) {
      const [x, y] = P(Math.floor(best / 7) - 3, now[best].h, 3 - (best % 7)); c.font = `800 ${(few ? 16 : 23) * d}px Mona, Arial, sans-serif`; c.textAlign = "center"; c.fillStyle = "#fff"; c.strokeStyle = "#24050f"; c.lineWidth = 6 * d; c.strokeText(label, x, y - 38 * d); c.fillText(label, x, y - 38 * d);
    }
  }
  function loop(t) {
    turn += (lean - turn) * 0.06;
    now.forEach((o, i) => { o.h += (want[i].h - o.h) * 0.13; o.e += (want[i].e - o.e) * 0.13; });
    frame(t);
    if (seen) requestAnimationFrame(loop); else going = false;
  }
  const start = () => { if (seen && !going && !calm) { going = true; requestAnimationFrame(loop); } else if (calm && W) { now.forEach((o, i) => Object.assign(o, want[i])); frame(0); } };
  new ResizeObserver(() => { d = Math.min(devicePixelRatio || 1, 2); W = el.width = Math.round(el.clientWidth * d); H = el.height = Math.round(el.clientHeight * d); if (calm) start(); }).observe(el);
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; start(); }).observe(el);
  addEventListener("pointermove", (e) => { lean = e.pointerType === "mouse" ? e.clientX / innerWidth - 0.5 : 0; }, { passive: true });

  return {
    names(a, b) { days = a; times = b; start(); },
    show(week, top, name) {
      week.cells.forEach((b, i) => { const m = mean(b), sure = b.n / (b.n + 1.6); want[i].h = 0.08 + 4.7 * Math.min(1, Math.max(0, (m - 0.08) / 0.72)) ** 1.75; want[i].e = sure * Math.min(1, Math.max(0.06, (m - 0.16) / 0.45)); });
      best = week.posts ? top : -1; label = name; start();
    },
    drop(i) { if (!calm) drops.push({ i, t: performance.now() }); },
  };
}
