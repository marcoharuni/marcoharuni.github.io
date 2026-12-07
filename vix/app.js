import { W, DAYS, SHORT, TIME, ROW, SAMPLES } from "./words.js";
import { HOURS, N, fresh, tryNext, bestSlot, learn, mean, audience } from "./learn.js";
import { write, gemini, savedKey } from "./ai.js";
import { quick, price } from "./offline.js";
import { paint as poster, save as posterFile, film, filmKind } from "./poster.js";
import { cutOut, warm } from "./cut.js";
import { skyline } from "./skyline.js";

const $ = (id) => document.getElementById(id), root = document.documentElement, B = document.body;
const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const fill = (s, o) => s.replace(/\{(\w)\}/g, (_, k) => o[k]);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const disk = { get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } } };
const okWeek = (w) => Array.isArray(w?.cells) && w.cells.length === N && Number.isFinite(w.posts) && w.cells.every((c) => c?.a > 0 && c?.b > 0 && c?.n >= 0);

const saved = disk.get("vix-week");
let week = okWeek(saved) ? saved : fresh(), sim = null, slot = bestSlot(week), running = false;
let ui = disk.get("vix-lang") === "sw" ? "sw" : "en", cap = "sw", i = 0, mine = null, post = null, typed = false, busy = false;
const t = (k) => W[ui][k];
const slotName = (n, l = ui) => ({ d: DAYS[l][Math.floor(n / 7)], t: TIME[l][HOURS[n % 7]] });

/* ---------- colour and the opening ---------- */
const VIX = ["#7d0f43", "#ffcfe4"]; // VIX keeps its own colours. A seller's colours appear only on that seller's poster.
function paint() {
  if (!B.classList.contains("on")) return;
  root.style.setProperty("--ac", VIX[0]); root.style.setProperty("--tint", VIX[1]);
  document.querySelector('meta[name="theme-color"]').content = VIX[1];
}
function show() {
  if (B.classList.contains("on")) return;
  B.classList.add("on"); paint();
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
$("logo").onclick = () => { if (busy) return; scrollTo(0, 0); hide(); pick(0); };
const seen = new IntersectionObserver((e) => { if (e[0].isIntersecting) show(); }, { rootMargin: "0px 0px -45% 0px" });
seen.observe($("create"));

// The opening: a glass lens wanders over the invisible brand and follows the pointer.
{
  const hero = $("top"), box = document.createElement("div"), line = document.createElement("div"), word = $("word").cloneNode(true);
  for (const a of ["id", "role", "aria-label"]) word.removeAttribute(a);
  line.className = "say"; line.append(document.querySelector(".say .a").cloneNode(true)); box.append(line, word); $("lens").append(box);
  let x = 0.78, y = 0.5, tx = x, ty = y, last = -9999, seenNow = false, going = false;
  hero.addEventListener("pointermove", (e) => { if (e.pointerType === "touch" && B.classList.contains("on")) return; const r = hero.getBoundingClientRect(); tx = (e.clientX - r.left) / r.width; ty = (e.clientY - r.top) / r.height; last = performance.now(); }, { passive: true });
  const put = () => { hero.style.setProperty("--x", `${(x * hero.clientWidth).toFixed(1)}px`); hero.style.setProperty("--y", `${(y * hero.clientHeight).toFixed(1)}px`); };
  const loop = (now) => {
    const on = B.classList.contains("on");
    if (now - last > 2600) { tx = 0.5 + 0.36 * Math.cos(now / 2300); ty = 0.56 + 0.12 * Math.sin(now / 1500); }
    x += (tx - x) * 0.07; y += (ty - y) * 0.07;
    if (!on) put();
    hero.style.setProperty("--px", on ? (x - 0.5).toFixed(4) : 0); hero.style.setProperty("--py", on ? (y - 0.5).toFixed(4) : 0);
    if (seenNow) requestAnimationFrame(loop); else going = false;
  };
  new IntersectionObserver(([e]) => { seenNow = e.isIntersecting; if (seenNow && !going && !calm) { going = true; requestAnimationFrame(loop); } }).observe(hero);
  put();
}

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
const shop = () => $("shop").value.trim() || "VIX";
function draw() {
  $("out").hidden = !post; B.classList.toggle("made", Boolean(post));
  $("sw").setAttribute("aria-pressed", cap === "sw"); $("en").setAttribute("aria-pressed", cap === "en");
  const n = slotName(slot); $("when").textContent = `${n.d}, ${n.t}`;
  $("why").textContent = week.posts ? fill(t("known"), { n: week.posts }) : t("guess");
  $("flip").hidden = !post || !(view.cut || view.spare); $("flip").textContent = t(view.cut ? "whole" : "cutb");
  if (!post) return;
  $("cap").value = post[cap]; $("cap").lang = cap; $("tags").textContent = post.tags.join(" "); $("aud").textContent = post[`aud_${ui}`];
  $("wa").href = `https://wa.me/?text=${encodeURIComponent(whole())}`; grow();
}

/* ---------- the poster ---------- */
const view = { photo: null, cut: null, box: null, pos: [0.5, 0.3], a: 0, b: 0, word: "Onekana", price: "", shop: "", ac: "", tint: "", t: 0, spare: null };
let file = null, job = null;
const pen = $("poster").getContext("2d");
function render() {
  const el = $("poster"), d = Math.min(devicePixelRatio || 1, 2), w = Math.round(el.clientWidth * d), h = Math.round(el.clientHeight * d);
  if (!w || !h) return;
  if (el.width !== w || el.height !== h) { el.width = w; el.height = h; }
  poster(pen, w, h, view);
}
new ResizeObserver(render).observe($("poster"));
const play = (key, ms) => new Promise((ok) => {
  if (calm || document.hidden) { view[key] = 1; render(); ok(); return; }
  const from = performance.now();
  const step = (now) => { view[key] = Math.min(1, Math.max(0, (now - from) / ms)); render(); if (view[key] < 1 && !document.hidden) requestAnimationFrame(step); else { view[key] = 1; render(); ok(); } };
  requestAnimationFrame(step);
});
// After it is made, the poster keeps moving while it is on screen.
let onScreen = false, alive = false, before = 0;
function living(now) {
  if (post && !busy) { view.t += Math.min(0.05, (now - before) / 1000); render(); }
  before = now; if (onScreen) requestAnimationFrame(living); else alive = false;
}
new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; if (onScreen && !alive && !calm) { alive = true; before = performance.now(); requestAnimationFrame(living); } }).observe($("poster"));
const image = async (src) => { const m = new Image(); m.src = src; await m.decode(); return m; };
function stage(photo, cut, box, pos, [ac, tint]) { Object.assign(view, { photo, cut, box, pos, ac, tint, a: 0, b: 0, spare: null }); file = null; render(); }
const keep = {};
async function sample(k) {
  const s = SAMPLES[k];
  keep[k] ??= Promise.all([image(s.src), s.cut ? image(s.cut).catch(() => null) : null]);
  return keep[k];
}
async function pick(k) {
  if (busy) return;
  const s = SAMPLES[k]; i = k; mine = null; job = null; post = null; typed = false;
  $("said").value = s.said[ui]; $("msg").textContent = ""; thumbs(); draw();
  try { const [photo, cut] = await sample(k); if (i === k && !mine && !busy) stage(photo, cut, cut && { x: s.box[0], y: s.box[1], w: s.box[2], h: s.box[3] }, s.pos, [s.ac, s.tint]); } catch { delete keep[k]; }
}
function own(src) { // any picture: a file or a camera frame
  const W0 = src.naturalWidth || src.videoWidth || src.width, H0 = src.naturalHeight || src.videoHeight || src.height, k = Math.min(1, 1500 / Math.max(W0, H0)), c = document.createElement("canvas");
  c.width = Math.round(W0 * k); c.height = Math.round(H0 * k); c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
  mine = c.toDataURL("image/jpeg", 0.5); post = null; $("msg").textContent = ""; $("said").value = ""; typed = true;
  stage(c, null, null, [0.5, 0.25], colours(c)); thumbs(); draw();
  const mineNow = mine; job = cutOut(c).then((r) => { if (r && mine === mineNow) Object.assign(view, r); });
  $("said").focus({ preventScroll: innerWidth <= 900 });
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
  const f = e.target.files[0]; e.target.value = ""; if (!f || busy) return;
  const url = URL.createObjectURL(f), m = new Image();
  m.onload = () => { own(m); URL.revokeObjectURL(url); };
  m.onerror = () => { $("msg").textContent = t("bad"); };
  m.src = url;
};
const small = () => new Promise((ok) => {
  const p = view.photo, w = p.naturalWidth || p.width, h = p.naturalHeight || p.height, k = Math.min(1, 900 / Math.max(w, h)), c = document.createElement("canvas");
  c.width = Math.round(w * k); c.height = Math.round(h * k); c.getContext("2d").drawImage(p, 0, 0, c.width, c.height); c.toBlob(ok, "image/jpeg", 0.82);
});
const bigWord = (r) => { const w = [r.word, r.sw.match(/[\p{L}'’]+/u)?.[0]].find((x) => x && /^[\p{L}'’]{3,9}$/u.test(x)) || "Onekana"; return w[0].toUpperCase() + w.slice(1).toLowerCase(); };
const bake = () => { file = null; posterFile(view).then((blob) => { file = blob && new File([blob], "VIX poster.jpg", { type: "image/jpeg" }); }); };
const say = (k) => { $("msg").textContent = t(k); };
$("form").onsubmit = async (e) => {
  e.preventDefault(); if (busy || !view.photo) return;
  const said = $("said").value.trim(); if (!said) { $("msg").textContent = t("need"); $("said").focus(); return; }
  busy = true; $("said").blur(); $("go").disabled = true; say(job ? "cutting" : "look"); B.classList.add("busy"); Object.assign(view, { a: 0, b: 0 }); render();
  if (innerWidth <= 900) $("live").scrollIntoView();
  const asked = small().catch(() => null).then((p) => write(said, p, shop()));
  asked.catch(() => {});
  if (job) await Promise.race([job, wait(30000)]); // the cut-out
  await wait(calm ? 0 : 250); await play("a", 1000); say("writing");
  const [got] = await Promise.allSettled([asked, wait(calm ? 0 : 700)]);
  let note = "";
  if (got.status === "fulfilled") post = got.value;
  else if (!mine && !typed) { post = structuredClone(SAMPLES[i].r); note = t("saved"); }
  else { post = quick(said, shop()); note = t("off"); }
  cap = "sw"; Object.assign(view, { word: bigWord(post), price: price(said), shop: shop(), b: 0, t: 0 });
  B.classList.add("drawing"); await play("b", 1900);
  B.classList.remove("busy", "drawing"); busy = false; $("go").disabled = false; $("msg").textContent = note; draw();
  bake();
};
$("flip").onclick = () => { // if the cut-out missed something, show the whole photo instead
  if (busy) return; const c = view.cut; view.cut = c ? null : view.spare; view.spare = c; view.b = 0; draw(); play("b", 1500); bake();
};
$("shop").oninput = () => { view.shop = shop(); disk.set("vix-shop", shop()); if (post) { render(); bake(); } };
$("shop").onkeydown = (e) => { if (e.key === "Enter") $("shop").blur(); };
function give(f) { const a = document.createElement("a"), url = URL.createObjectURL(f); a.href = url; a.download = f.name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 8000); }
$("keep").onclick = () => { if (file) give(file); };
let filming = false;
$("reel").onclick = async () => {
  if (filming || busy || !post) return;
  filming = true;
  try { give(await film({ ...view }, (n) => { $("reel").textContent = fill(t("rec"), { n }); })); } catch { $("reel").hidden = true; }
  filming = false; $("reel").textContent = t("reel");
};
// On a phone, send the poster and the words together. On a laptop, open WhatsApp with the words.
$("wa").onclick = (e) => {
  if (!file || !matchMedia("(pointer:coarse)").matches || !navigator.canShare?.({ files: [file] })) return;
  e.preventDefault(); navigator.share({ files: [file], text: whole() }).catch(() => {});
};

/* ---------- camera ---------- */
let stream = null;
const camOff = () => { stream?.getTracks().forEach((x) => x.stop()); stream = null; if ($("cambox").open) $("cambox").close(); };
$("keep").hidden = Boolean(globalThis.claude); $("reel").hidden = Boolean(globalThis.claude) || !filmKind();
$("cam").hidden = !navigator.mediaDevices?.getUserMedia || matchMedia("(pointer:coarse)").matches || Boolean(globalThis.claude);
$("cam").onclick = async () => {
  if (busy) return;
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 } } }); $("video").srcObject = stream; $("cambox").showModal(); warm(); } catch { $("msg").textContent = t("camno"); }
};
$("snap").onclick = () => { if ($("video").videoWidth) { own($("video")); camOff(); } };
$("camoff").onclick = camOff; $("cambox").onclose = camOff;
$("said").oninput = () => { typed = true; };
$("cap").oninput = () => { if (post) { post[cap] = $("cap").value; $("wa").href = `https://wa.me/?text=${encodeURIComponent(whole())}`; grow(); } };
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
const city = skyline($("city"), calm);
function table() {
  const s = sim || week, top = bestSlot(s), n = slotName(top);
  city.names(SHORT[ui], HOURS.map((h) => ROW[ui][h])); city.show(s, top, `${n.d}, ${n.t}`);
  $("city").setAttribute("aria-label", `${t("best")}: ${n.d}, ${n.t}`);
  $("q2").textContent = fill(t("ask"), slotName(slot)); $("ask").hidden = Boolean(sim);
  if (!sim) { $("lead").textContent = t("lp"); $("simn").hidden = true; $("sim").textContent = t("sim"); }
}
$("ask").onclick = (e) => {
  const r = e.target.closest("[data-r]"); if (!r) return;
  city.drop(slot); learn(week, slot, Number(r.dataset.r)); disk.set("vix-week", week); slot = bestSlot(week); table(); draw();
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
    if (!calm) { city.drop(k); table(); $("lead").textContent = fill(t("run"), { n }); await wait(n < 14 ? 190 : 60); }
  }
  table();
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

if (typeof disk.get("vix-shop") === "string") $("shop").value = disk.get("vix-shop");
pick(0); words(); setup();
// On a laptop, get the cut-out tool ready early. On a phone, wait until it is needed, to save data.
if (!matchMedia("(pointer:coarse)").matches && !navigator.connection?.saveData) setTimeout(() => { warm(); SAMPLES.forEach((_, k) => sample(k).catch(() => {})); }, 4000);
addEventListener("resize", grow);
document.fonts?.load("900 100px Mona").then(() => { grow(); render(); });
if ("serviceWorker" in navigator && location.protocol === "https:" && !globalThis.claude) navigator.serviceWorker.register("sw.js").catch(() => {});
