import { W, DAYS, SHORT, TIME, ROW, SAMPLES } from "./words.js";
import { HOURS, N, fresh, tryNext, bestSlot, learn, mean, audience } from "./learn.js";
import { write, gemini, savedKey } from "./ai.js";

const $ = (id) => document.getElementById(id), root = document.documentElement, B = document.body;
const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const fill = (s, o) => s.replace(/\{(\w)\}/g, (_, k) => o[k]);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const disk = { get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } } };
const okWeek = (w) => Array.isArray(w?.cells) && w.cells.length === N && Number.isFinite(w.posts) && w.cells.every((c) => c?.a > 0 && c?.b > 0 && c?.n >= 0);

const saved = disk.get("vix-week");
let week = okWeek(saved) ? saved : fresh(), sim = null, slot = bestSlot(week), running = false;
let ui = disk.get("vix-lang") === "sw" ? "sw" : "en", cap = "sw", i = 0, mine = null, post = null, typed = false;
const t = (k) => W[ui][k];
const slotName = (n, l = ui) => ({ d: DAYS[l][Math.floor(n / 7)], t: TIME[l][HOURS[n % 7]] });

/* ---------- colour and the opening ---------- */
let paintNow = [SAMPLES[0].ac, SAMPLES[0].tint];
function paint(ac, tint) {
  paintNow = [ac, tint];
  if (!B.classList.contains("on")) return;
  root.style.setProperty("--ac", ac); root.style.setProperty("--tint", tint);
  document.querySelector('meta[name="theme-color"]').content = tint;
}
function show() {
  if (B.classList.contains("on")) return;
  B.classList.add("on"); paint(...paintNow);
  $("word").setAttribute("aria-label", "visible");
  document.querySelector(".say .q").setAttribute("aria-hidden", "true"); document.querySelector(".say .a").removeAttribute("aria-hidden");
  $("reveal").textContent = t("start");
}
function hide() {
  B.classList.remove("on"); root.style.removeProperty("--ac"); root.style.removeProperty("--tint");
  $("word").setAttribute("aria-label", "invisible?"); $("reveal").textContent = t("reveal");
  document.querySelector(".say .q").removeAttribute("aria-hidden"); document.querySelector(".say .a").setAttribute("aria-hidden", "true");
}
$("reveal").onclick = () => (B.classList.contains("on") ? $("create").scrollIntoView() : show());
$("logo").onclick = () => { scrollTo(0, 0); hide(); pick(0); };
const seen = new IntersectionObserver((e) => { if (e[0].isIntersecting) show(); }, { rootMargin: "0px 0px -45% 0px" });
seen.observe($("create"));

/* ---------- create ---------- */
const grow = () => { const c = $("cap"); c.style.height = "auto"; c.style.height = `${c.scrollHeight}px`; };
function thumbs() {
  $("ths").replaceChildren(...SAMPLES.map((s, k) => thumb(s.src, !mine && k === i, () => pick(k), `Sample ${k + 1}`)), ...(mine ? [thumb(mine, true, () => {}, "Your photo")] : []));
}
function thumb(src, on, click, label) {
  const b = document.createElement("button"), m = new Image();
  b.type = "button"; b.className = "th"; b.onclick = click; b.setAttribute("aria-label", label); b.setAttribute("aria-pressed", on);
  m.src = src; m.alt = ""; b.append(m); return b;
}
const whole = () => (post ? `${post[cap]}\n\n${post.tags.join(" ")}` : "");
function overlay() {
  $("seen").textContent = post ? post[cap] : ""; $("seentags").textContent = post ? post.tags.join(" ") : "";
  $("wa").href = `https://wa.me/?text=${encodeURIComponent(whole())}`;
}
function draw() {
  $("cap").value = post ? post[cap] : ""; $("cap").placeholder = t("empty"); $("cap").lang = cap; $("cap").readOnly = !post;
  $("sw").setAttribute("aria-pressed", cap === "sw"); $("en").setAttribute("aria-pressed", cap === "en");
  $("tags").textContent = post ? post.tags.join(" ") : ""; $("aud").textContent = post ? post[`aud_${ui}`] : "";
  const n = slotName(slot); $("when").textContent = `${n.d}, ${n.t}`;
  $("why").textContent = week.posts ? fill(t("known"), { n: week.posts }) : t("guess");
  for (const id of ["wa", "copy", "posted"]) { $(id).style.opacity = post ? 1 : 0.4; $(id).style.pointerEvents = post ? "" : "none"; }
  B.classList.toggle("bare", !post); overlay(); grow();
}
function pick(k) {
  const s = SAMPLES[k]; i = k; mine = null; post = structuredClone(s.r); typed = false;
  $("shot").src = s.src; $("shot").style.objectPosition = s.pos; $("said").value = s.said[ui]; $("msg").textContent = "";
  paint(s.ac, s.tint); thumbs(); draw();
}
// Take an accent and a ground from the colours of the photo itself.
function colours(img) {
  try {
    const c = document.createElement("canvas"); c.width = c.height = 48; const x = c.getContext("2d"); x.drawImage(img, 0, 0, 48, 48);
    const p = x.getImageData(0, 0, 48, 48).data, hue = new Float64Array(36); let sum = 0;
    for (let y = 8; y < 46; y++) for (let q = 12; q < 36; q++) {
      const o = (y * 48 + q) * 4, r = p[o] / 255, g = p[o + 1] / 255, b = p[o + 2] / 255, M = Math.max(r, g, b), d = M - Math.min(r, g, b);
      if (M < 0.15 || d / M < 0.3) continue;
      const h = 60 * (M === r ? ((g - b) / d + 6) % 6 : M === g ? (b - r) / d + 2 : (r - g) / d + 4);
      const w = d * ((h > 10 && h < 42 && d / M < 0.66) || (h > 65 && h < 150) ? 0.18 : 1); // play down skin and leaves
      hue[Math.min(35, (h / 10) | 0)] += w; sum += w;
    }
    if (sum < 18) return ["#2a2f3a", "#dfe5ee"];
    const h = hue.indexOf(Math.max(...hue)) * 10 + 5;
    return [`hsl(${h} 78% ${h > 40 && h < 200 ? 24 : 33}%)`, `hsl(${h} 95% 87%)`];
  } catch { return ["#21121b", "#f1e6ec"]; }
}
$("file").onchange = (e) => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  const url = URL.createObjectURL(f), m = new Image();
  m.onload = () => { mine = url; post = null; $("shot").src = url; $("shot").style.objectPosition = "50% 22%"; paint(...colours(m)); $("said").value = ""; $("msg").textContent = ""; thumbs(); draw(); $("said").focus({ preventScroll: innerWidth <= 900 }); };
  m.onerror = () => { $("msg").textContent = t("bad"); };
  m.src = url;
};
async function small() {
  const m = new Image(); m.src = $("shot").src; await m.decode();
  const k = Math.min(1, 900 / Math.max(m.naturalWidth, m.naturalHeight)), c = document.createElement("canvas");
  c.width = Math.round(m.naturalWidth * k); c.height = Math.round(m.naturalHeight * k); c.getContext("2d").drawImage(m, 0, 0, c.width, c.height);
  return new Promise((r) => c.toBlob(r, "image/jpeg", 0.82));
}
let busy = false;
$("form").onsubmit = async (e) => {
  e.preventDefault(); if (busy) return;
  const said = $("said").value.trim(); if (!said) { $("msg").textContent = t("need"); $("said").focus(); return; }
  busy = true; $("msg").textContent = ""; $("go").disabled = true; $("think").textContent = t("look"); B.classList.add("busy");
  const later = setTimeout(() => { $("think").textContent = t("writing"); }, 1900);
  if (innerWidth <= 900) $("live").scrollIntoView();
  const [got] = await Promise.allSettled([small().catch(() => null).then((p) => write(said, p)), wait(calm ? 0 : 1500)]);
  clearTimeout(later);
  if (got.status === "fulfilled") { post = got.value; cap = "sw"; }
  else if (!mine && !typed) { post = structuredClone(SAMPLES[i].r); $("msg").textContent = t("saved"); }
  else $("msg").textContent = t("off");
  busy = false; $("go").disabled = false; B.classList.remove("busy"); draw();
};
$("said").oninput = () => { typed = true; };
$("cap").oninput = () => { if (post) { post[cap] = $("cap").value; overlay(); grow(); } };
$("sw").onclick = () => { cap = "sw"; draw(); };
$("en").onclick = () => { cap = "en"; draw(); };
$("copy").onclick = async () => { try { await navigator.clipboard.writeText(whole()); $("copy").textContent = t("copied"); } catch { $("cap").select(); } setTimeout(() => { $("copy").textContent = t("copy"); }, 1600); };
$("posted").onclick = () => { sim = null; table(); $("learn").scrollIntoView(); };

/* ---------- speaking ---------- */
const Rec = globalThis.SpeechRecognition || globalThis.webkitSpeechRecognition; let rec = null;
$("mic").onclick = () => {
  if (!Rec) { $("msg").textContent = t("mic"); return; }
  if (rec) { rec.stop(); return; }
  rec = new Rec(); rec.lang = ui === "sw" ? "sw-TZ" : "en-GB"; rec.interimResults = true;
  const label = $("mic").querySelector("span"); $("mic").classList.add("hot"); label.textContent = t("listen"); $("msg").textContent = "";
  rec.onresult = (e) => { $("said").value = [...e.results].map((r) => r[0].transcript).join(" ").slice(0, 200); typed = true; };
  rec.onerror = (e) => { if (e.error !== "no-speech" && e.error !== "aborted") $("msg").textContent = t("mic"); };
  rec.onend = () => { rec = null; $("mic").classList.remove("hot"); label.textContent = t("speak"); };
  try { rec.start(); } catch { rec.onend(); $("msg").textContent = t("mic"); }
};

/* ---------- learn ---------- */
const cells = [];
function table() {
  if (!cells.length || $("grid").dataset.l !== ui) {
    const el = (c, tx) => { const n = document.createElement("i"); n.className = c; n.textContent = tx; return n; };
    cells.length = 0; const all = [el("", "")]; SHORT[ui].forEach((d) => all.push(el("", d)));
    HOURS.forEach((h, s) => { all.push(el("r", ROW[ui][h])); for (let d = 0; d < 7; d++) { const c = document.createElement("div"); c.className = "cell"; cells[d * 7 + s] = c; all.push(c); } });
    $("grid").replaceChildren(...all); $("grid").dataset.l = ui; $("grid").setAttribute("role", "img");
  }
  const s = sim || week, top = bestSlot(s);
  cells.forEach((c, k) => { const b = s.cells[k], e = b.n / (b.n + 1.6); c.style.setProperty("--o", Math.max(0, Math.min(1, e * (mean(b) - 0.2) / 0.5)).toFixed(3)); c.classList.toggle("top", k === top && s.posts > 0); });
  const n = slotName(top); $("grid").setAttribute("aria-label", `${t("best")}: ${n.d}, ${n.t}`);
  $("q2").textContent = fill(t("ask"), slotName(slot)); $("ask").hidden = Boolean(sim);
  if (!sim) { $("lead").textContent = t("lp"); $("simn").hidden = true; $("sim").textContent = t("sim"); }
}
$("ask").onclick = (e) => {
  const r = e.target.closest("[data-r]"); if (!r) return;
  learn(week, slot, Number(r.dataset.r)); disk.set("vix-week", week); slot = bestSlot(week); table(); draw();
};
// 200 pretend shops: how often does a post do great when guessing, and after VIX has learned from 80 posts?
function compare(shops = 200) {
  let hits = 0, guess = 0;
  for (let k = 0; k < N; k++) guess += audience(k) / N;
  for (let s = 0; s < shops; s++) { const w = fresh(); for (let n = 0; n < 100; n++) { const k = tryNext(w), h = Math.random() < audience(k) ? 1 : 0; learn(w, k, h); if (n >= 80) hits += h; } }
  return { guess: Math.round(guess * 100), learned: Math.round(hits / shops / 20 * 100) };
}
$("sim").onclick = async () => {
  if (running) return;
  if (sim) { sim = null; table(); return; }
  running = true; sim = fresh(); $("sim").disabled = true; $("simn").textContent = t("simn"); $("simn").hidden = false;
  for (let n = 1; n <= 100; n++) {
    const k = tryNext(sim), hit = Math.random() < audience(k) ? 1 : 0; learn(sim, k, hit);
    if (!calm) { cells.forEach((c) => c.classList.remove("now")); table(); cells[k].classList.add("now"); $("lead").textContent = fill(t("run"), { n }); await wait(n < 12 ? 130 : 48); }
  }
  cells.forEach((c) => c.classList.remove("now")); table();
  const avg = compare();
  $("lead").textContent = fill(t("res"), { ...slotName(bestSlot(sim)), a: avg.guess, b: avg.learned });
  $("sim").textContent = t("back"); $("sim").disabled = false; running = false;
};

/* ---------- language ---------- */
function words() {
  root.lang = ui; $("lang").textContent = t("other");
  document.querySelectorAll("[data-t]").forEach((n) => { n.textContent = t(n.dataset.t); });
  $("reveal").textContent = t(B.classList.contains("on") ? "start" : "reveal"); $("said").placeholder = t("ph");
  if (!mine && !typed) $("said").value = SAMPLES[i].said[ui];
  table(); draw();
}
$("lang").onclick = () => { if (running) return; ui = ui === "en" ? "sw" : "en"; sim = null; disk.set("vix-lang", ui); words(); };

/* ---------- presenter setup: add #setup to the address ---------- */
function setup() { if (location.hash === "#setup" && !$("setup").open) { $("key").value = savedKey.get(); $("keymsg").textContent = ""; $("setup").showModal(); } }
$("keysave").onclick = async () => {
  const k = $("key").value.trim(); if (!k) return; $("keymsg").textContent = "Testing";
  try { const r = await gemini(k, "Gauni jekundu, elfu hamsini", null); savedKey.set(k); $("keymsg").textContent = `It works: ${r.sw}`; } catch (e) { $("keymsg").textContent = `That key did not work (${e.message}).`; }
};
$("keydel").onclick = () => { savedKey.set(""); $("key").value = ""; $("keymsg").textContent = "Key removed."; };
$("keyform").onsubmit = () => { $("setup").close(); };
$("setup").onclose = () => { if (location.hash === "#setup") location.hash = ""; };
addEventListener("hashchange", setup);

pick(0); words(); setup();
addEventListener("resize", grow);
document.fonts?.ready.then(grow);
if ("serviceWorker" in navigator && location.protocol === "https:" && !globalThis.claude) navigator.serviceWorker.register("sw.js").catch(() => {});
