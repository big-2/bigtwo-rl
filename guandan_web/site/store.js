// Settings, the game in progress and the practice record. Kept in this browser, and mirrored to the page's
// private database when it has one, so that phone and laptop share one record.
const read = (key, other) => { try { return JSON.parse(localStorage.getItem(key)) ?? other; } catch { return other; } };
const write = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode */ } };

export const settings = { table: 'jade', speed: 'normal', coach: true, counter: false, autopass: true, foes: 'v6', partner: 'v6', mode: 'practice', level: 'random', ...read('gd.settings', {}) };
export const saveSettings = () => write('gd.settings', settings);
export const savedGame = () => read('gd.game', null);
export const saveGame = (g) => write('gd.game', g);

const device = read('gd.device', null) || Math.random().toString(36).slice(2, 8);
write('gd.device', device);
let own = read('gd.record', []); // rows made here
let others = []; // rows from other devices
let col = null, timer, onChange = () => {};
const dayOf = (t) => { const d = new Date(t); return [d.getFullYear(), d.getMonth() + 1, d.getDate()].map((n) => String(n).padStart(2, '0')).join('-'); };

export const record = () => [...own, ...others].sort((a, b) => a.t - b.t);
export const today = () => { const d = dayOf(Date.now()); return record().filter((r) => dayOf(r.t) === d); };
export function addRecord(row) {
  own = [...own, { t: Date.now(), ...row }].slice(-3000);
  write('gd.record', own);
  clearTimeout(timer);
  timer = setTimeout(push, 1500);
}
async function push() {
  if (!col || !own.length) return;
  const day = dayOf(own.at(-1).t);
  try { await col.doc(`${day}-${device}`).set({ rows: JSON.stringify(own.filter((r) => dayOf(r.t) === day)) }); } catch { /* try again next time */ }
}
export async function connect(changed) {
  onChange = changed;
  try {
    const [db, user] = await Promise.all([window.claude?.use?.('db'), window.claude?.use?.('user')]);
    const id = db && user && (await user.id());
    if (!id) return;
    col = db.collection(`data/users/${id}`);
    const snap = await col.get();
    const stored = snap.docs.map((d) => [d.id, d.data().rows]);
    const parse = (s) => { try { return JSON.parse(s).filter((r) => Number.isFinite(r.t)); } catch { return []; } };
    others = stored.filter(([k]) => !k.endsWith(device)).flatMap(([, s]) => parse(s));
    // This browser may have been cleared, or may hold days that never reached the database.
    const seen = new Set(own.map((r) => r.t));
    own = [...own, ...stored.filter(([k]) => k.endsWith(device)).flatMap(([, s]) => parse(s)).filter((r) => !seen.has(r.t))].sort((a, b) => a.t - b.t);
    write('gd.record', own);
    const have = new Map(stored);
    for (const day of new Set(own.map((r) => dayOf(r.t)))) {
      const rows = JSON.stringify(own.filter((r) => dayOf(r.t) === day));
      if (have.get(`${day}-${device}`) !== rows) await col.doc(`${day}-${device}`).set({ rows });
    }
    onChange();
  } catch { /* the local record still works */ }
}
