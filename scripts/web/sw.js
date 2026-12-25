/* JARVIS service worker: makes the site installable and fast to reopen.
   - Page (index.html): network first, so the per-start token is always current;
     the cached copy is only used when the server is unreachable.
   - Static files and CDN libraries/fonts: served from cache instantly, refreshed
     in the background.
   - API: never answered from cache while online (prices and positions must be
     live); the last response is kept only as an offline fallback. */
const VERSION = "jv-2";
const SHELL = VERSION + "-shell", ASSETS = VERSION + "-assets", API = VERSION + "-api";

self.addEventListener("install", e => {
  e.waitUntil(caches.open(ASSETS).then(c => c.addAll(["/static/app.css", "/static/app.js"])).catch(() => {}));
  self.skipWaiting();
});

self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => !k.startsWith(VERSION)).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

async function networkFirst(req, cacheName) {
  const cache = await caches.open(cacheName);
  try {
    const res = await fetch(req);
    if (res.ok) cache.put(req, res.clone());
    return res;
  } catch (err) {
    const hit = await cache.match(req);
    if (!hit) throw err;
    // Mark it: the page must SAY it is showing saved data, never pass an old
    // number off as live (it did until 2026-09-28).
    const headers = new Headers(hit.headers);
    headers.set("X-JARVIS-Offline", hit.headers.get("Date") || "unknown");
    return new Response(await hit.blob(), { status: hit.status, statusText: hit.statusText, headers });
  }
}

async function staleWhileRevalidate(req, event) {
  const cache = await caches.open(ASSETS);
  const hit = await cache.match(req);
  const update = fetch(req).then(res => { if (res.ok || res.type === "opaque") cache.put(req, res.clone()); return res; });
  if (hit) { event.waitUntil(update.catch(() => {})); return hit; }
  return update;
}

self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET") return;                       // chat, actions: straight to the server
  const url = new URL(req.url);
  if (url.origin === location.origin) {
    if (req.mode === "navigate" || url.pathname === "/" || url.pathname === "/index.html") {
      e.respondWith(networkFirst(req, SHELL));
    } else if (url.pathname.startsWith("/static/")) {
      e.respondWith(staleWhileRevalidate(req, e));
    } else if (url.pathname.startsWith("/api/") && !url.pathname.startsWith("/api/job/")) {
      e.respondWith(networkFirst(req, API));
    }
  } else if (url.hostname === "cdn.jsdelivr.net" || url.hostname.endsWith("fonts.googleapis.com") || url.hostname.endsWith("fonts.gstatic.com")) {
    e.respondWith(staleWhileRevalidate(req, e));
  }
});
