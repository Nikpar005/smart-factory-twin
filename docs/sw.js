// αυτόματα παραγόμενο από tools/make_sw.py
const CACHE = "sft-fc50fcaa5f";
const FILES = ["./", "GLTFLoader.js", "data.json", "fonts/ibm-plex-mono-latin-500-normal.woff2", "fonts/ibm-plex-mono-latin-600-normal.woff2", "fonts/inter-greek-400-normal.woff2", "fonts/inter-greek-500-normal.woff2", "fonts/inter-greek-600-normal.woff2", "fonts/inter-latin-400-normal.woff2", "fonts/inter-latin-500-normal.woff2", "fonts/inter-latin-600-normal.woff2", "gfx.js", "icon-192.png", "icon-512.png", "index.html", "manifest.webmanifest", "mp/hand_landmark_full.tflite", "mp/hand_landmark_lite.tflite", "mp/hands.binarypb", "mp/hands.js", "mp/hands_solution_packed_assets.data", "mp/hands_solution_packed_assets_loader.js", "mp/hands_solution_simd_wasm_bin.data", "mp/hands_solution_simd_wasm_bin.js", "mp/hands_solution_simd_wasm_bin.wasm", "mp/hands_solution_wasm_bin.js", "mp/hands_solution_wasm_bin.wasm", "post.js", "three.min.js"];
self.addEventListener("install", (e) => {
  e.waitUntil((async () => {
    const c = await caches.open(CACHE);
    await Promise.all(FILES.map((f) => c.add(f).catch(() => {})));
    const all = await self.clients.matchAll(); all.forEach((cl) => cl.postMessage("cached"));
    self.skipWaiting();
  })());
});
self.addEventListener("activate", (e) => {
  e.waitUntil((async () => { for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k); await self.clients.claim(); })());
});
self.addEventListener("fetch", (e) => {
  const r = e.request; if (r.method !== "GET" || new URL(r.url).origin !== location.origin) return;
  const fresh = r.mode === "navigate" || /(index\.html|data\.json|manifest\.json)$/.test(r.url);
  e.respondWith((async () => {
    const c = await caches.open(CACHE);
    if (fresh) {
      try { const n = await Promise.race([fetch(r), new Promise((_, j) => setTimeout(j, 3500))]); if (n && n.ok) c.put(r, n.clone()); return n; }
      catch (_) { return (await c.match(r, {ignoreSearch: true})) || (await c.match("./")) || Response.error(); }
    }
    const hit = await c.match(r, {ignoreSearch: true}); if (hit) return hit;
    try { const n = await fetch(r); if (n && n.ok) c.put(r, n.clone()); return n; } catch (_) { return Response.error(); }
  })());
});
