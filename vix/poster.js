// Draws the poster. One function for the screen, the animation and the saved picture.
// v.a  0..1  the background of the photo disappears
// v.b  0..1  colour floods in, the word becomes visible, the person steps forward, the price rises
const INK = "#21121b";
const clamp = (x) => Math.min(1, Math.max(0, x));
const span = (t, from, to) => clamp((t - from) / (to - from));
const soft = (x) => x * x * (3 - 2 * x);
const out = (x) => 1 - (1 - x) ** 4;
const mix = (p, q, k) => p + (q - p) * k;
const font = (c, weight, px, wide = true) => {
  c.font = `${weight} ${px}px Mona, "Arial Black", Arial, sans-serif`;
  if ("fontStretch" in c) c.fontStretch = wide ? "expanded" : "normal";
  if ("letterSpacing" in c) c.letterSpacing = `${-px * (wide ? 0.035 : 0.01)}px`;
};

// The word is set as wide as the poster and repeated down to the floor.
function measure(c, W, top, bottom, v) {
  font(c, 900, 100);
  const size = Math.min((W * 0.93 * 100) / c.measureText(v.word).width, (bottom - top) * 0.46);
  return { size, pitch: size * (/[gjpqy]/.test(v.word) ? 0.98 : 0.84), cap: size * 0.74 };
}
function rows(c, W, top, bottom, v, t, { size, pitch, cap }) {
  font(c, 900, size);
  const n = Math.ceil((bottom - top - cap * 0.3) / pitch);
  c.textBaseline = "alphabetic"; c.lineJoin = "round"; c.fillStyle = c.strokeStyle = v.ac; c.lineWidth = Math.max(1, W / 430);
  for (let r = 0; r < n; r++) {
    const y = top + cap + r * pitch, x = W * 0.032, on = soft(span(t, 0.28 + r * 0.07, 0.62 + r * 0.07));
    c.globalAlpha = 0.5; c.strokeText(v.word, x, y); c.globalAlpha = 1;
    if (r > (v.cut ? 1 : 0) || !on) continue; // the first lines become solid, the rest stay transparent
    c.save(); c.beginPath(); c.rect(0, y + size * 0.26 - on * size * 1.1, W, size * 1.1); c.clip(); c.fillText(v.word, x, y); c.restore();
  }
}

export function paint(c, W, H, v) {
  c.setTransform(1, 0, 0, 1, 0, 0); c.globalAlpha = 1; c.imageSmoothingQuality = "high";
  c.fillStyle = "#fff"; c.fillRect(0, 0, W, H);
  if (!v.photo) return;
  const pw = v.photo.naturalWidth || v.photo.width, ph = v.photo.naturalHeight || v.photo.height, b = v.b;
  const band = Math.min(H * 0.115, W * 0.17), floor = H - band * (b > 0 ? 1 : 0), top = Math.max(H * 0.095, W * 0.1);

  // where the photo starts: filling the frame
  const s0 = Math.max(W / pw, H / ph), x0 = (W - pw * s0) * v.pos[0], y0 = (H - ph * s0) * v.pos[1], go = soft(span(b, 0.05, 0.75));
  const M = measure(c, W, top, H - band, v);
  const behind = () => {
    if (!b) return;
    c.save(); c.beginPath(); c.arc(W / 2, H * 0.55, out(span(b, 0, 0.55)) * Math.hypot(W, H) * 0.8, 0, 7); c.clip();
    c.fillStyle = v.tint; c.fillRect(0, 0, W, H); rows(c, W, top, floor, v, b, M); c.restore();
  };

  if (v.cut) {
    const B = v.box, touchL = B.x < pw * 0.012, touchR = B.x + B.w > pw * 0.988;
    const head = top + Math.min(M.cap * 0.42, H * 0.1), s1 = Math.min((floor - head) / B.h, (W * (touchL || touchR ? 1 : 0.97)) / B.w);
    const x1 = (touchL && !touchR ? 0 : touchR && !touchL ? W - B.w * s1 : (W - B.w * s1) / 2) - B.x * s1, y1 = floor + 1 - (B.y + B.h) * s1;
    const s = mix(s0, s1, go), x = mix(x0, x1, go), y = mix(y0, y1, go);
    behind();
    if (v.a < 1 && !b) { c.globalAlpha = 1 - soft(v.a); c.drawImage(v.photo, x, y, pw * s, ph * s); c.globalAlpha = 1; }
    if (v.a > 0 || b) c.drawImage(v.cut, x, y, pw * s, ph * s);
  } else {
    // no clean cut-out: the whole photo becomes a window in the poster
    const m = W * 0.11 * go, wx = m, wy = mix(0, top + M.pitch, go), ww = W - m * 2, wh = mix(H, floor - top - M.pitch - W * 0.05, go), r = W * 0.05 * go;
    const k = Math.max(ww / pw, wh / ph);
    behind(); c.save(); c.beginPath(); c.roundRect(wx, wy, ww, wh, r); c.clip(); c.fillStyle = "#fff"; c.fillRect(wx, wy, ww, wh);
    c.globalAlpha = mix(1 - 0.82 * soft(v.a), 1, soft(span(b, 0, 0.4))); c.drawImage(v.photo, wx + (ww - pw * k) * v.pos[0], wy + (wh - ph * k) * v.pos[1], pw * k, ph * k); c.restore();
  }

  if (b) {
    const up = out(span(b, 0.55, 0.95)), y = H - band * up, mid = y + band * 0.53;
    c.fillStyle = v.ac; c.fillRect(0, y, W, band + 2); c.fillStyle = "#fff"; c.textBaseline = "middle";
    font(c, 850, band * 0.44); c.fillText(v.price ? `TZS ${v.price}` : v.shop, W * 0.04, mid);
    font(c, 600, band * 0.23, false); c.textAlign = "right"; c.fillText("Agiza WhatsApp", W * 0.96, mid); c.textAlign = "left";
  }
  if (v.sign) { font(c, 700, W * 0.034, false); c.fillStyle = INK; c.textBaseline = "middle"; c.fillText(v.shop, W * 0.04, top * 0.52); }
}

export function save(v) {
  const el = document.createElement("canvas"); el.width = 1080; el.height = 1350;
  paint(el.getContext("2d"), 1080, 1350, { ...v, a: 1, b: 1, sign: true });
  return new Promise((ok) => el.toBlob(ok, "image/jpeg", 0.92));
}
