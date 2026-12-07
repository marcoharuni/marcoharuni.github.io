// Writes a post without any AI connection, so VIX still works on weak internet.
// It keeps the seller's own words and adds a tested opening line, in both languages.
const UNIT = { moja: 1, mbili: 2, tatu: 3, nne: 4, tano: 5, sita: 6, saba: 7, nane: 8, tisa: 9 };
const TEN = { kumi: 10, ishirini: 20, thelathini: 30, arobaini: 40, hamsini: 50, sitini: 60, sabini: 70, themanini: 80, tisini: 90 };
const NUM = `(?:${Object.keys(TEN).join("|")}|${Object.keys(UNIT).join("|")})`;
const COIN = "(?:tzs|tshs?|shs?|shilingi|shillings?)\\.?";
const value = (w) => w.split(/\s+na\s+|\s+/).reduce((s, x) => s + (TEN[x] || UNIT[x] || 0), 0);
const PRICES = [
  [new RegExp(`laki\\s+(${NUM}(?:\\s+na\\s+${NUM})?)(?:\\s+na\\s+elfu\\s+(${NUM}(?:\\s+na\\s+${NUM})?))?`, "i"), (m) => value(m[1].toLowerCase()) * 1e5 + (m[2] ? value(m[2].toLowerCase()) * 1e3 : 0)],
  [new RegExp(`elfu\\s+(${NUM}(?:\\s+na\\s+${NUM})?)`, "i"), (m) => value(m[1].toLowerCase()) * 1e3],
  [/elfu\s+(\d{1,3})\b/i, (m) => m[1] * 1e3],
  [/(\d{1,3})\s*(?:k\b|thousand|elfu)/i, (m) => m[1] * 1e3],
  [new RegExp(`(?:${COIN}\\s*)?(\\d{1,3}(?:[,. ]\\d{3})+|\\d{4,8})`, "i"), (m) => Number(m[1].replace(/\D/g, ""))],
  [new RegExp(`${COIN}\\s*(\\d{2,3})\\b`, "i"), (m) => Number(m[1])],
];
function find(said) { for (const [re, get] of PRICES) { const m = said.match(re); if (m && get(m) > 0) return { n: get(m), text: m[0] }; } return null; }
export const price = (said) => { const p = find(said); return p ? p.n.toLocaleString("en-US") : ""; };

// word, Kiswahili, link word, English, kind
const THINGS = [
  ["dress", "Gauni", "la", "dress", "her"], ["dresses", "Magauni", "ya", "dresses", "her"], ["skirt", "Sketi", "ya", "skirt", "her"], ["skirts", "Sketi", "za", "skirts", "her"], ["blouse", "Blauzi", "ya", "blouse", "her"], ["kaftan", "Kaftani", "ya", "kaftan", "her"], ["kaftans", "Kaftani", "za", "kaftans", "her"],
  ["shirt", "Shati", "la", "shirt", "wear"], ["shirts", "Mashati", "ya", "shirts", "wear"], ["trousers", "Suruali", "ya", "trousers", "wear"], ["jeans", "Jinzi", "ya", "jeans", "wear"], ["jacket", "Jaketi", "la", "jacket", "wear"], ["coat", "Koti", "la", "coat", "wear"], ["suit", "Suti", "ya", "suit", "wear"], ["t-shirt", "Fulana", "ya", "T-shirt", "wear"], ["fabric", "Kitambaa", "cha", "fabric", "wear"], ["clothes", "Nguo", "za", "clothes", "wear"], ["outfit", "Vazi", "la", "outfit", "wear"],
  ["shoes", "Viatu", "vya", "shoes", "feet"], ["sneakers", "Raba", "za", "sneakers", "feet"], ["sandals", "Sendo", "za", "sandals", "feet"], ["bag", "Mkoba", "wa", "bag", "bag"], ["handbag", "Mkoba", "wa", "handbag", "bag"], ["bags", "Mikoba", "ya", "bags", "bag"],
  ["hat", "Kofia", "ya", "hat", "small"], ["cap", "Kofia", "ya", "cap", "small"], ["scarf", "Mtandio", "wa", "scarf", "small"], ["necklace", "Mkufu", "wa", "necklace", "small"], ["earrings", "Hereni", "za", "earrings", "small"], ["watch", "Saa", "ya", "watch", "small"], ["bracelet", "Bangili", "ya", "bracelet", "small"], ["ring", "Pete", "ya", "ring", "small"], ["sunglasses", "Miwani", "ya", "sunglasses", "small"],
];
const ALSO = { raba: 19, sendo: 20, begi: 21, kitenge: 16, vitenge: 16, batiki: 16, kanga: 16, dera: 0, abaya: 0, kilemba: 26, tisheti: 14, jinzi: 10, kiatu: 18 };
const COLOURS = [["red", "nyekundu", /\w*ekundu/], ["black", "nyeusi", /\w*eusi/], ["white", "nyeupe", /\w*eupe/], ["blue", "ya bluu", /bluu|buluu/], ["green", "ya kijani", /kijani/], ["yellow", "ya njano", /m?a?njano/], ["orange", "ya machungwa", /chungwa|machungwa/], ["purple", "ya zambarau", /zambarau/], ["pink", "ya waridi", /waridi|pinki/], ["brown", "ya kahawia", /kahawia/], ["gold", "ya dhahabu", /dhahabu/], ["grey", "ya kijivu", /kijivu/], ["maroon", "ya maroon", /maroon|maruni/]];
const LINES = {
  wear: [["Onekana", "Wikendi hii, onekana.", "This weekend, be seen."], ["Ng'ara", "Leo ni siku yako ya kung'ara.", "Today is your day to shine."], ["Vaa", "Vaa mara moja, utaulizwa mara kumi.", "Wear it once, get asked ten times."]],
  feet: [["Hatua", "Kila hatua ionekane.", "Let every step be seen."], ["Tembea", "Tembea kama barabara ni yako.", "Walk like you own the road."]],
  bag: [["Beba", "Beba mtindo wako popote.", "Carry your style everywhere."], ["Onekana", "Toka kwa mtindo, onekana.", "Step out and be seen."]],
  small: [["Mvuto", "Kitu kidogo, mvuto mkubwa.", "A small thing, a big difference."]],
  any: [["Simama", "Simama hapo hapo. Ulichokuwa unatafuta ni hiki.", "Stop right there. This is what you were looking for."]],
};
const TAGS = { wear: ["#MitindoTanzania", "#DarFashion", "#TanzaniaFashion", "#NguoTanzania"], feet: ["#ViatuTanzania", "#MitindoTanzania", "#DarFashion", "#ShoesTanzania"], bag: ["#MikobaTanzania", "#MitindoTanzania", "#DarFashion", "#BagsTanzania"], small: ["#UremboTanzania", "#MitindoTanzania", "#DarFashion", "#Accessories"], any: ["#BiasharaTanzania", "#NunuaTanzania", "#DarEsSalaam", "#Tanzania"] };
const WHO = { her: ["Women choosing an outfit for the weekend or a celebration", "Wanawake wanaotafuta vazi la wikendi au sherehe"], wear: ["People choosing an outfit for work, the weekend or a celebration", "Watu wanaotafuta vazi la kazini, wikendi au sherehe"], feet: ["People who want to finish their outfit well", "Watu wanaotaka kukamilisha mwonekano wao"], bag: ["People who want one bag for work and going out", "Watu wanaotaka mkoba wa kazini na wa mtoko"], small: ["People looking for a gift or a finishing touch", "Watu wanaotafuta zawadi au urembo wa kukamilisha vazi"], any: ["People near you who buy on WhatsApp and Instagram", "Watu wa karibu wanaonunua kupitia WhatsApp na Instagram"] };

let turn = 0;
const upper = (s) => (/^\p{Ll}\p{Lu}/u.test(s) ? s : s.charAt(0).toUpperCase() + s.slice(1));
export function quick(said, shop) {
  const p = find(said), low = said.toLowerCase(), words = low.match(/[\p{L}-]+/gu) || [];
  let own = (p ? said.replace(p.text, " ") : said).replace(new RegExp(`\\b${COIN}(?=\\s|$|[,.])|/=`, "gi"), " ").replace(/\s+/g, " ").replace(/(?:\s|^)(?:kwa bei ya|bei ni|bei|kwa|at|for|only|tu)\s*[,.]?\s*$/i, "").replace(/[\s,.;:!-]+$/, "").trim();
  own = upper(own) || shop;
  const en = THINGS.find((t) => words.includes(t[0])), sw = en ? null : THINGS.find((t) => words.includes(t[1].toLowerCase())) || THINGS[ALSO[words.find((w) => w in ALSO)]];
  const thing = en || sw, kind = thing?.[4] || "any", c = COLOURS.filter((x) => (en ? words.includes(x[0]) : words.some((w) => new RegExp(`^(?:${x[2].source})$`).test(w)))).slice(0, 2);
  const swOwn = en ? `${en[1]}${c.length ? ` ${en[2]} rangi ${c.map((x) => x[1]).join(" na ")}` : ""}` : own;
  const enOwn = sw && !words.some((w) => w in ALSO) ? upper(`${c.map((x) => x[0]).join(" and ")} ${sw[3]}`.trim()) : own;
  const group = kind === "her" ? "wear" : kind, pick = LINES[group], line = pick[turn++ % pick.length], cost = p ? `, TZS ${p.n.toLocaleString("en-US")}` : "";
  const tag = `#${shop.split(/[^\p{L}\p{N}]+/u).map(upper).join("")}`;
  return { word: line[0], sw: `${line[1]} ${swOwn}${cost}. Tuandikie WhatsApp uagize leo.`, en: `${line[2]} ${enOwn}${cost}. Message us on WhatsApp to order today.`,
    tags: [...TAGS[group], ...(tag.length > 2 ? [tag] : [])].slice(0, 5), aud_en: WHO[kind][0], aud_sw: WHO[kind][1] };
}
