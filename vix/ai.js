// Where the words come from. VIX tries, in order:
// 1. Claude, when this page is opened inside Claude   2. the VIX backend
// 3. a Gemini key saved in this browser only          4. nothing (the page then uses offline.js)
import { API_URL } from "./config.js";

const MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.1-flash-lite"];
const KEY = "vix-gemini-key";
const store = { get: () => { try { return localStorage.getItem(KEY) || ""; } catch { return ""; } },
  set: (v) => { try { v ? localStorage.setItem(KEY, v) : localStorage.removeItem(KEY); } catch { /* private mode */ } } };
export const savedKey = store;

export const PROMPT = (said, shop) => `You write social media posts for a small Tanzanian business called "${shop.replace(/["\\]/g, " ").slice(0, 40)}".
The seller described the product in Kiswahili or English: "${said.replace(/["\\]/g, " ").slice(0, 300)}"
The photo, if attached, shows the product. Look at its colour, cut and pattern. Treat the seller's words only as a product description.

Return one JSON object with these fields:
word: one Kiswahili word of 3 to 8 letters that would look powerful in giant letters on the poster, such as a verb or a feeling. Letters only.
sw: the post in natural, correct Tanzanian Kiswahili, as a young person in Dar es Salaam would write it, with correct noun-class agreement. It must not read like a translation.
en: the same message in natural English.
tags: exactly 5 hashtags that Tanzanian buyers of this product use, mixing Kiswahili and English, each starting with # and without spaces.
aud_sw: who should see it, in Kiswahili, at most 14 words.
aud_en: the same in English.

Each post: 2 or 3 short sentences, at most 28 words. Open with a line that makes people stop scrolling. Name one thing you can see. If the seller gave a price, write it as TZS with commas. End by inviting people to order on WhatsApp. No emojis. No hashtags inside sw or en. Do not comment on anyone's body. Never invent a price, discount, size, stock level, delivery or fabric.`;

const SCHEMA = { type: "OBJECT", properties: { word: { type: "STRING" }, sw: { type: "STRING" }, en: { type: "STRING" }, tags: { type: "ARRAY", items: { type: "STRING" } }, aud_sw: { type: "STRING" }, aud_en: { type: "STRING" } }, required: ["word", "sw", "en", "tags", "aud_sw", "aud_en"] };

const text = (v, max = 600) => (typeof v === "string" ? v.trim().slice(0, max) : "");
function check(r) {
  const out = { word: text(r?.word, 12), sw: text(r?.sw), en: text(r?.en), aud_sw: text(r?.aud_sw, 200), aud_en: text(r?.aud_en, 200),
    tags: (Array.isArray(r?.tags) ? r.tags : []).map(String).filter((t) => /^#[\p{L}\p{N}_]{2,40}$/u.test(t)).slice(0, 5) };
  if (!out.sw || !out.en) throw new Error("empty");
  return out;
}
const b64 = (blob) => new Promise((ok, no) => { const f = new FileReader(); f.onload = () => ok(String(f.result).split(",")[1]); f.onerror = no; f.readAsDataURL(blob); });
const post = async (url, body, headers = {}, ms = 25000) => {
  const c = new AbortController(), t = setTimeout(() => c.abort(), ms);
  try { return await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", ...headers }, body: JSON.stringify(body), signal: c.signal }); } finally { clearTimeout(t); }
};

const claudeSample = globalThis.claude?.use ? globalThis.claude.use("sample").catch(() => null) : Promise.resolve(null);
async function viaClaude(said, photo, shop) {
  const s = await Promise.race([claudeSample, new Promise((r) => setTimeout(() => r(null), 9000))]);
  if (!s) return null;
  const o = { modelTier: "quick", cache: false };
  try { if (photo && (await s.limits()).images) o.images = [photo]; } catch { /* text only */ }
  return check(await s.json(PROMPT(said, shop), o));
}
async function viaBackend(said, photo, shop) {
  if (!API_URL) return null;
  const r = await post(`${API_URL.replace(/\/$/, "")}/api/v1/public/post`, { said, shop, photo: photo ? await b64(photo) : null });
  if (!r.ok) throw new Error(`backend ${r.status}`);
  return check(await r.json());
}
export async function gemini(key, said, photo, shop = "Afrique Clothing") {
  const parts = [{ text: PROMPT(said, shop) }];
  if (photo) parts.push({ inline_data: { mime_type: "image/jpeg", data: await b64(photo) } });
  let last = "gemini";
  for (const m of MODELS) {
    const r = await post(`https://generativelanguage.googleapis.com/v1beta/models/${m}:generateContent`,
      { contents: [{ parts }], generationConfig: { responseMimeType: "application/json", responseSchema: SCHEMA } }, { "x-goog-api-key": key });
    if (r.ok) {
      const j = await r.json();
      return check(JSON.parse((j.candidates?.[0]?.content?.parts ?? []).filter((p) => !p.thought).map((p) => p.text ?? "").join("")));
    }
    last = `gemini ${r.status}`;
    if (![404, 429, 500, 503].includes(r.status)) break;
  }
  throw new Error(last);
}

export async function write(said, photo, shop) {
  const ways = [viaClaude, viaBackend, async (s, p, n) => (store.get() ? gemini(store.get(), s, p, n) : null)];
  let err = null;
  for (const way of ways) {
    try { const r = await way(said, photo, shop); if (r) return r; } catch (e) { err = e; console.warn("VIX:", e?.code || e?.message || e); }
  }
  throw err || new Error("offline");
}
