// Every word in the interface, in English and Kiswahili, plus the four sample products.
export const DAYS = { en: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], sw: ["Jumatatu", "Jumanne", "Jumatano", "Alhamisi", "Ijumaa", "Jumamosi", "Jumapili"] };
export const SHORT = { en: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], sw: ["Jtt", "Jnn", "Jtn", "Alh", "Iju", "Jms", "Jpl"] };
export const TIME = { en: { 8: "8 am", 10: "10 am", 12: "12 noon", 14: "2 pm", 16: "4 pm", 18: "6 pm", 20: "8 pm" },
  sw: { 8: "saa 2 asubuhi", 10: "saa 4 asubuhi", 12: "saa 6 mchana", 14: "saa 8 mchana", 16: "saa 10 jioni", 18: "saa 12 jioni", 20: "saa 2 usiku" } };
export const ROW = { en: TIME.en, sw: { 8: "2 asb", 10: "4 asb", 12: "6 mch", 14: "8 mch", 16: "10 jio", 18: "12 jio", 20: "2 usk" } };

export const W = {
  en: { other: "Kiswahili", reveal: "Make it visible", start: "Create a post",
    h: "One photo. One sentence.", add: "Add your photo", cam: "Use camera", snap: "Take photo", close: "Close", camno: "The camera is not available. Add a photo instead.", label: "Tell VIX what you are selling", ph: "Maroon dress, TZS 75,000",
    speak: "Speak", listen: "Listening", go: "Make it visible", look: "Looking at your photo", writing: "Writing in Kiswahili", need: "Type or say what you are selling first.",
    reach: "Who to reach", best: "Best time to post", tags: "Hashtags", guess: "A starting guess. It improves with every result.", known: "Learned from {n} of your results.",
    wa: "Share on WhatsApp", save: "Save poster", reel: "Save video", rec: "Filming {n}", whole: "Whole photo", cutb: "Cut out", copy: "Copy", copied: "Copied", posted: "I posted it",
    saved: "Saved example, shown without the AI.", off: "Offline mode: written on this device.", cutting: "Cutting it out", mic: "Speaking is not available in this browser. Please type instead.", bad: "That photo did not open. Try a JPG or PNG.",
    lh: "It learns when your customers are watching.", lp: "Post, then tell VIX how it went. Tall towers are times that work. Transparent ones are still a guess.", ask: "How did {d}, {t} go?", low: "Quiet", ok: "Okay", great: "Great",
    sim: "Watch it learn from 100 posts", run: "Post {n} of 100", res: "Best time found: {d}, {t}. Guessing the time, {a} in 100 posts do great. After VIX learns, {b} in 100 do.", simn: "Simulation. One pretend shop on screen, averages from 200.", back: "Back to my week",
    how: "How it works", howp: "Each tower is a Beta distribution: what VIX believes about posting at that time. Thompson sampling draws once from every tower and tries the highest, so VIX explores first, then settles on what works. Nearby times share what they learn.",
    ph2: "Tested with Afrique Clothing", p1: "captions tested", p2: "minutes saved", p3: "from the founder", t1: "10 posts, pay as you go", t2: "a month, up to 60 posts",
    foot: "Photos: Afrique Clothing. Clothing prices are examples. VIX prepares each post and you publish it." },
  sw: { other: "English", reveal: "Ifanye ionekane", start: "Tengeneza chapisho",
    h: "Picha moja. Sentensi moja.", add: "Weka picha yako", cam: "Tumia kamera", snap: "Piga picha", close: "Funga", camno: "Kamera haipatikani. Weka picha badala yake.", label: "Iambie VIX unauza nini", ph: "Gauni la maroon, TZS 75,000",
    speak: "Sema", listen: "Nasikiliza", go: "Ifanye ionekane", look: "Naangalia picha yako", writing: "Naandika kwa Kiswahili", need: "Andika au sema kwanza unauza nini.",
    reach: "Wa kuwafikia", best: "Muda bora wa kuchapisha", tags: "Hashtag", guess: "Ni makadirio ya mwanzo. Yanaboreka kwa kila tokeo.", known: "Imejifunza kutokana na matokeo yako {n}.",
    wa: "Tuma WhatsApp", save: "Hifadhi bango", reel: "Hifadhi video", rec: "Narekodi {n}", whole: "Picha nzima", cutb: "Ondoa mandhari", copy: "Nakili", copied: "Imenakiliwa", posted: "Nimechapisha",
    saved: "Mfano uliohifadhiwa, bila AI.", off: "Bila intaneti: imeandikwa kwenye kifaa hiki.", cutting: "Naondoa mandhari ya nyuma", mic: "Kuongea hakupatikani kwenye kivinjari hiki. Tafadhali andika.", bad: "Picha hiyo haikufunguka. Jaribu JPG au PNG.",
    lh: "Inajifunza wateja wako wanaangalia saa ngapi.", lp: "Chapisha, kisha iambie VIX ilikuwaje. Minara mirefu ni muda unaofaa. Minara angavu bado ni makadirio.", ask: "{d}, {t}: ilikuwaje?", low: "Kimya", ok: "Wastani", great: "Safi sana",
    sim: "Ione ikijifunza kwa machapisho 100", run: "Chapisho {n} kati ya 100", res: "Muda bora: {d}, {t}. Ukikisia muda, machapisho {a} kati ya 100 hufanya vizuri. VIX ikijifunza, {b} kati ya 100.", simn: "Igizo. Duka moja la kubuni kwenye skrini, wastani wa maduka 200.", back: "Rudi kwenye wiki yangu",
    how: "Inavyofanya kazi", howp: "Kila mnara ni Beta distribution: imani ya VIX kuhusu kuchapisha muda huo. Thompson sampling huchota mara moja kutoka kila mnara na kujaribu ulio juu zaidi. Hivyo VIX huchunguza kwanza, kisha hubaki na unaofanya vizuri.",
    ph2: "Imejaribiwa na Afrique Clothing", p1: "maelezo yamejaribiwa", p2: "dakika zimeokolewa", p3: "kutoka kwa mwanzilishi", t1: "machapisho 10, lipa unapotumia", t2: "kwa mwezi, hadi machapisho 60",
    foot: "Picha: Afrique Clothing. Bei za nguo ni mifano. VIX huandaa chapisho, wewe unalichapisha." } };

export const SAMPLES = [
  { src: "assets/maroon.jpg", cut: "assets/maroon-cut.webp", box: [0, 133, 895, 1397], pos: [0.5, 0.1], ac: "#7d0f43", tint: "#ffcfe4", said: { en: "Maroon dress, TZS 75,000", sw: "Gauni la maroon, TZS 75,000" },
    r: { word: "Geuka", sw: "Geuka mara moja, watu watageuka mara mbili. Gauni la maroon lenye marinda, TZS 75,000. Tuandikie WhatsApp uagize leo.", en: "Turn once, and they will look twice. The ruffled maroon dress, TZS 75,000. Message us on WhatsApp to order today.", tags: ["#MitindoTanzania", "#VaaKitenge", "#DarFashion", "#GauniLaMtoko", "#AfriqueClothing"], aud_en: "Women aged 18 to 30 looking for a weekend outfit", aud_sw: "Wanawake wa miaka 18 hadi 30 wanaotafuta vazi la wikendi" } },
  { src: "assets/four.jpg", cut: "assets/four-cut.webp", box: [120, 150, 677, 810], pos: [0.5, 0.4], ac: "#2023b4", tint: "#ffbfdc", said: { en: "Batik kaftans, TZS 90,000", sw: "Kaftani za batiki, TZS 90,000" },
    r: { word: "Rangi", sw: "Marafiki wanne, rangi zote. Kaftani za batiki, TZS 90,000 kila moja. Tuandikie WhatsApp mchague zenu.", en: "Four friends, every colour. Batik kaftans, TZS 90,000 each. Message us on WhatsApp and choose yours.", tags: ["#BatikiTanzania", "#BatikKaftan", "#MitindoTanzania", "#VaaBatiki", "#AfriqueClothing"], aud_en: "Groups of friends dressing for birthdays, kitchen parties and holidays", aud_sw: "Makundi ya marafiki wanaojiandaa kwa sherehe na likizo" } },
  { src: "assets/print.jpg", cut: "assets/print-cut.webp", box: [117, 138, 704, 1341], pos: [0.45, 0.25], ac: "#a83a06", tint: "#ffd39c", said: { en: "Two-print skirt, TZS 85,000", sw: "Sketi ya vitenge, TZS 85,000" },
    r: { word: "Jua", sw: "Jua la Dar, sketi ya Dar. Vitenge viwili kwenye sketi moja, TZS 85,000. Tuandikie WhatsApp uagize yako.", en: "Made for the Dar sun. Two prints in one skirt, TZS 85,000. Message us on WhatsApp to get yours.", tags: ["#SketiYaKitenge", "#KitengeStyle", "#MitindoTanzania", "#DarFashion", "#AfriqueClothing"], aud_en: "Women who love bold prints for brunch, travel and weekends", aud_sw: "Wanawake wanaopenda vitenge vya rangi kwa mtoko na safari" } },
  { src: "assets/swing.jpg", pos: [0.6, 0.2], ac: "#1d2740", tint: "#d9e3f3", said: { en: "Long print skirt, TZS 70,000", sw: "Sketi ndefu, TZS 70,000" },
    r: { word: "Kipekee", sw: "Nyeusi na nyeupe, lakini si ya kawaida. Sketi ndefu ya kitenge, TZS 70,000. Tuandikie WhatsApp uagize leo.", en: "Black and white, but never ordinary. The long print skirt, TZS 70,000. Message us on WhatsApp to order.", tags: ["#SketiNdefu", "#KitengeStyle", "#MitindoTanzania", "#OfficeLookTZ", "#AfriqueClothing"], aud_en: "Women who want one skirt for the office and the weekend", aud_sw: "Wanawake wanaotaka sketi moja ya kazini na ya wikendi" } },
];
