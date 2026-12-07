// Keeps VIX opening on weak internet. Fresh files first, saved copies if the network fails.
const CACHE = "vix-3";
const FILES = ["./", "index.html", "style.css", "app.js", "ai.js", "learn.js", "words.js", "config.js", "poster.js", "skyline.js", "offline.js", "cut.js", "cut.worker.js", "assets/mona.woff2", "assets/hero.webp", "assets/maroon.jpg", "assets/four.jpg", "assets/print.jpg", "assets/swing.jpg", "assets/maroon-cut.webp", "assets/four-cut.webp", "assets/print-cut.webp", "assets/icon.png"];
self.addEventListener("install", (e) => { e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener("activate", (e) => { e.waitUntil(caches.keys().then((k) => Promise.all(k.filter((n) => n.startsWith("vix-") && n !== CACHE).map((n) => caches.delete(n)))).then(() => self.clients.claim())); });
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin) return;
  // The large cut-out tool never changes, so use the saved copy first.
  if (u.pathname.includes("/lib/")) { e.respondWith(caches.match(e.request).then((m) => m || fetch(e.request).then((r) => { if (r.ok) { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); } return r; }))); return; }
  e.respondWith(fetch(e.request).then((r) => { if (r.ok) { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); } return r; }).catch(() => caches.match(e.request, { ignoreSearch: true }).then((m) => m || caches.match("index.html"))));
});
