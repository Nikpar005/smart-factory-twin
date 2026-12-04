"""Δημιουργεί docs/sw.js (service worker για λειτουργία χωρίς internet) με τη λίστα όλων των αρχείων του docs/.
Εκτέλεση μετά από κάθε αλλαγή:  python tools/make_sw.py"""
import hashlib, json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
skip = {"sw.js", "README.md"}
files = sorted(p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*") if p.is_file() and p.name not in skip and "README" not in p.name and "example" not in p.name)
h = hashlib.md5(b"".join((DOCS / f).read_bytes() for f in files)).hexdigest()[:10]
sw = f'''// αυτόματα παραγόμενο από tools/make_sw.py
const CACHE = "sft-{h}";
const FILES = {json.dumps(["./"] + files, ensure_ascii=False)};
self.addEventListener("install", (e) => {{
  e.waitUntil((async () => {{
    const c = await caches.open(CACHE);
    await Promise.all(FILES.map((f) => c.add(f).catch(() => {{}})));
    const all = await self.clients.matchAll(); all.forEach((cl) => cl.postMessage("cached"));
    self.skipWaiting();
  }})());
}});
self.addEventListener("activate", (e) => {{
  e.waitUntil((async () => {{ for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k); await self.clients.claim(); }})());
}});
self.addEventListener("fetch", (e) => {{
  const r = e.request; if (r.method !== "GET" || new URL(r.url).origin !== location.origin) return;
  const fresh = r.mode === "navigate" || /(index\\.html|data\\.json|manifest\\.json)$/.test(r.url);
  e.respondWith((async () => {{
    const c = await caches.open(CACHE);
    if (fresh) {{
      try {{ const n = await Promise.race([fetch(r), new Promise((_, j) => setTimeout(j, 3500))]); if (n && n.ok) c.put(r, n.clone()); return n; }}
      catch (_) {{ return (await c.match(r, {{ignoreSearch: true}})) || (await c.match("./")) || Response.error(); }}
    }}
    const hit = await c.match(r, {{ignoreSearch: true}}); if (hit) return hit;
    try {{ const n = await fetch(r); if (n && n.ok) c.put(r, n.clone()); return n; }} catch (_) {{ return Response.error(); }}
  }})());
}});
'''
(DOCS / "sw.js").write_text(sw, encoding="utf-8")
print("sw.js:", len(files), "αρχεία, cache", h)
