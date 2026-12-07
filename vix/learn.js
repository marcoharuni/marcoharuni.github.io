// The learning engine: Thompson sampling over 49 posting slots (7 days x 7 times).
// Each slot keeps a Beta(a, b) belief about how likely a post there is to do well.
export const HOURS = [8, 10, 12, 14, 16, 18, 20];
export const N = 49;

// Weak starting beliefs: evenings and lunch are slightly favoured, nothing is certain.
export const fresh = () => ({
  posts: 0,
  cells: Array.from({ length: N }, (_, i) => {
    const h = HOURS[i % 7];
    const friday = Math.floor(i / 7) === 4 && h === 18 ? 0.05 : 0;
    return { a: friday + (h >= 18 ? 1.5 : h === 12 ? 1.25 : 1), b: h <= 8 ? 1.4 : 1, n: 0 };
  }),
});

const normal = () => {
  let u = 0;
  while (!u) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
};

// Marsaglia and Tsang's method, with the standard boost for shape < 1.
function gamma(k) {
  if (k < 1) return gamma(k + 1) * Math.random() ** (1 / k);
  const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    const x = normal(), v = (1 + c * x) ** 3;
    if (v > 0 && Math.log(1 - Math.random()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
  }
}
const beta = (a, b) => { const x = gamma(a); return x / (x + gamma(b)); };

export const mean = (c) => c.a / (c.a + c.b);

// Explore: draw one sample per slot and try the luckiest.
export function tryNext(s) {
  let best = 0, top = -1;
  s.cells.forEach((c, i) => { const v = beta(c.a, c.b); if (v > top) { top = v; best = i; } });
  return best;
}

// Advise: the slot with the highest average belief.
export function bestSlot(s) {
  let best = 0;
  s.cells.forEach((c, i) => { if (mean(c) > mean(s.cells[best]) + 1e-9) best = i; });
  return best;
}

// Learn: reward is 1 (great), 0.5 (ok) or 0 (low). Nearby times learn a little too.
export function learn(s, i, reward) {
  const day = Math.floor(i / 7), slot = i % 7;
  s.posts += 1;
  s.cells.forEach((c, j) => {
    const dd = Math.abs(Math.floor(j / 7) - day), ds = Math.abs((j % 7) - slot);
    const w = Math.exp(-(Math.min(dd, 7 - dd) ** 2) / 2.4 - ds ** 2 / 1.4);
    if (w < 0.04) return;
    c.a += w * reward; c.b += w * (1 - reward); c.n += w;
  });
}

// A pretend audience for the simulation. VIX never sees these numbers, only the results.
export function audience(i) {
  const day = Math.floor(i / 7), h = HOURS[i % 7];
  const bump = (d, t, peak) => {
    const g = Math.min(Math.abs(day - d), 7 - Math.abs(day - d));
    return peak * Math.exp(-(g ** 2) / 2.2 - ((h - t) ** 2) / 9);
  };
  return Math.min(0.92, 0.1 + bump(4, 19, 0.8) + bump(6, 12, 0.42));
}
