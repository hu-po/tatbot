// Run in the Flow project tab (javascript_tool). Scrolls the virtualized grid, reads every tile's
// prompt (through its Reuse prompt button) and image URL, fetches the originals with the page's session, and downloads ONE zip:
// batches.json plus bNN-K.jpg files. Returns a summary. Selectors were current on 2026-11-24.
const T = new Uint32Array(256);
for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; T[n] = c >>> 0; }
const crc = u => { let c = 0xFFFFFFFF; for (let i = 0; i < u.length; i++) c = T[(c ^ u[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; };
const sleep = ms => new Promise(r => setTimeout(r, ms));
const box = () => document.querySelector('[contenteditable="true"]');
// A tile shows a 512 px preview, flow.google.com/asb/<id>=s512-rw (since 2026-11-24); =s0 is the original.
const original = src => src.replace(/=s\d+(-rw)?$/, '=s0');
// The preview host is the page's own and needs its session; a signed flow-content.google URL fails CORS with one.
const credentials = src => new URL(src).origin === location.origin ? 'include' : 'omit';
const seen = {};  // media id -> its prompt; each image counted once however often it is seen
let order = 0;
// A tile shows only a generated title. Its "Reuse prompt" button puts the prompt Flow received into the box.
const grab = async () => {
  for (const t of document.querySelectorAll('flow-grid-tile-container')) {
    const i = t.querySelector('img[data-media-id]');
    if (!i || i.naturalWidth <= 200 || i.dataset.mediaId in seen) continue;
    const b = [...t.querySelectorAll('button')].find(b => /Reuse prompt/.test(b.innerText + b.getAttribute('aria-label')));
    if (!b) continue;
    b.click(); await sleep(700);
    seen[i.dataset.mediaId] = { src: original(i.src), prompt: box().innerText.trim(), created: '', order: order++ };
  }
};
const sc = [...document.querySelectorAll('*')].find(e => e.scrollHeight > e.clientHeight + 500 && /auto|scroll/.test(getComputedStyle(e).overflowY));
if (sc) { sc.scrollTop = 0; await sleep(800); }  // a grid that fits the window has no scroller
await grab();
for (let k = 0; sc && k < 400 && sc.scrollTop + sc.clientHeight < sc.scrollHeight - 2; k++) {
  sc.scrollTop += 350; await sleep(450); await grab();
}
box().focus(); document.execCommand('selectAll'); document.execCommand('delete');
const enc = new TextEncoder(); const files = []; const meta = [];
const groups = new Map();  // one entry per prompt, in the grid's order (newest first)
for (const v of Object.values(seen).sort((a, b) => a.order - b.order)) {
  const key = v.prompt + '\u0000' + v.created;
  if (!groups.has(key)) groups.set(key, { prompt: v.prompt, created: v.created, imgs: [] });
  groups.get(key).imgs.push(v.src);
}
const list = [...groups.values()];
for (let i = 0; i < list.length; i++) {
  const names = [];
  for (let k = 0; k < list[i].imgs.length; k++) {
    const r = await fetch(list[i].imgs[k], { credentials: credentials(list[i].imgs[k]) });
    if (!r.ok) throw new Error(`image ${i}-${k}: ${r.status}`);
    const name = `b${String(i).padStart(2, '0')}-${k}.jpg`;
    files.push([name, new Uint8Array(await r.arrayBuffer())]); names.push({ file: name });
  }
  meta.push({ batch: i, prompt: list[i].prompt, created: list[i].created, images: names });
}
files.push(['batches.json', enc.encode(JSON.stringify({ project: location.href, fetched_utc: new Date().toISOString(), batches: meta }, null, 1))]);
const parts = [], cen = []; let off = 0;
for (const [name, data] of files) {  // a stored (uncompressed) zip: JPEGs gain nothing from deflate
  const nb = enc.encode(name), c = crc(data);
  const h = new DataView(new ArrayBuffer(30)); h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true);
  h.setUint32(14, c, true); h.setUint32(18, data.length, true); h.setUint32(22, data.length, true); h.setUint16(26, nb.length, true);
  parts.push(new Uint8Array(h.buffer), nb, data);
  const ch = new DataView(new ArrayBuffer(46)); ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true);
  ch.setUint32(16, c, true); ch.setUint32(20, data.length, true); ch.setUint32(24, data.length, true); ch.setUint16(28, nb.length, true); ch.setUint32(42, off, true);
  cen.push(new Uint8Array(ch.buffer), nb); off += 30 + nb.length + data.length;
}
const cenSize = cen.reduce((a, p) => a + p.length, 0);
const e = new DataView(new ArrayBuffer(22)); e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true);
e.setUint16(10, files.length, true); e.setUint32(12, cenSize, true); e.setUint32(16, off, true);
const blob = new Blob([...parts, ...cen, new Uint8Array(e.buffer)], { type: 'application/zip' });
const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
a.download = `flow-${location.pathname.split('/').pop()}-${Date.now()}.zip`; document.body.appendChild(a); a.click(); a.remove();
JSON.stringify({ batches: list.length, images: files.length - 1, bytes: blob.size, file: a.download });
