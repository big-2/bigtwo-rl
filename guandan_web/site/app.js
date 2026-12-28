import {
  advance, BOMB, cardName, explain, gradeOf, isJoker, moveName, PASS, playText, RANKS, SEATS, shortFoe, strength, SUITS,
  THEMES, themeOf, unseen, wildOf,
} from './rules.js';
import * as store from './store.js';

const $ = (id) => document.getElementById(id), { settings } = store;
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const signed = (x, d = 1) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(d);
const newSeed = () => Math.floor(Math.random() * 2 ** 48);

// ---- Engine: one worker plays, the other (the lab) runs playouts ----

const assets = {};
class Engine {
  constructor(code) {
    this.jobs = new Map();
    this.next = 0;
    this.nets = {};
    this.worker = new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })));
    this.worker.onmessage = ({ data: { id, out, error } }) => {
      const { done, fail } = this.jobs.get(id);
      this.jobs.delete(id);
      if (error) fail(new Error(error)); else done(out);
    };
  }
  call(cmd, args) {
    return new Promise((done, fail) => {
      this.jobs.set(++this.next, { done, fail });
      this.worker.postMessage({ id: this.next, cmd, args });
    });
  }
  net(name) {
    return (this.nets[name] ??= netFile(name).then((data) => this.call('net', { name, data })));
  }
}
async function get(url, progress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  if (!progress || !res.body) return res.arrayBuffer();
  const parts = [], reader = res.body.getReader();
  for (let r; !(r = await reader.read()).done;) { parts.push(r.value); progress(r.value.length); }
  return new Blob(parts).arrayBuffer();
}
const netFile = (name, progress) => (assets[name] ??= get(`nets/${name}.json`, progress).then(unpack));
function unpack(json) {
  const text = atob(JSON.parse(new TextDecoder().decode(json))), out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out.buffer;
}
let main, lab;

// ---- Bots ----

const LEVELS = [
  ['v6', 'Expert', 'the strongest bot, v6'], ['v4', 'Strong', 'loses to v6 in 2 hands of 3'],
  ['v2', 'Medium', 'loses to v6 in 4 hands of 5'], ['v1', 'Easy', 'still learning'],
];
const levelName = (id) => LEVELS.find((l) => l[0] === id)[1];
const PACE = { slow: 1500, normal: 850, fast: 380, instant: 0 };

// ---- Cards ----

const SUIT_PATHS = {
  H: 'M12 21C5 15.5 2.5 12 2.5 8.3 2.5 5.3 4.7 3.2 7.3 3.2c2 0 3.7 1.1 4.7 3 1-1.9 2.7-3 4.7-3 2.6 0 4.8 2.1 4.8 5.1C21.5 12 19 15.5 12 21z',
  D: 'M12 1.8c2.2 4 4.9 7.2 8 10.2-3.1 3-5.8 6.2-8 10.2C9.8 18.2 7.1 15 4 12c3.1-3 5.8-6.2 8-10.2z',
  S: 'M12 2c1.5 3.6 9 7.3 9 12.2 0 2.6-1.9 4.4-4.2 4.4-1.5 0-2.8-.7-3.6-1.9.2 2.2 1 3.9 2.5 5.3H8.3c1.5-1.4 2.3-3.1 2.5-5.3-.8 1.2-2.1 1.9-3.6 1.9C4.9 18.6 3 16.8 3 14.2 3 9.3 10.5 5.6 12 2z',
  C: 'M12 2a4.6 4.6 0 0 1 4 6.9 4.7 4.7 0 1 1-2.8 8c.2 2 .9 3.7 2.3 5.1h-7c1.4-1.4 2.1-3.1 2.3-5.1a4.7 4.7 0 1 1-2.8-8A4.6 4.6 0 0 1 12 2z',
};
const face = (c) => {
  const red = c === 53 || (!isJoker(c) && 'HD'.includes(SUITS[c & 3]));
  return `<span class="face${red ? ' red' : ''}" aria-hidden="true">${isJoker(c)
    ? '<b class="jk">JOKER</b>'
    : `<b>${RANKS[c >> 2]}</b><svg viewBox="0 0 24 24"><path d="${SUIT_PATHS[SUITS[c & 3]]}"/></svg>`}</span>`;
};
const inOrder = (cards, level) => cards.toSorted((a, b) => strength(a, level) - strength(b, level) || a - b);
/** Table order: sets first in a full house, runs from low to high with wilds in their gaps. */
function tableOrder(m, level) {
  const wild = wildOf(level), natural = m.cards.filter((c) => c !== wild), wilds = m.cards.filter((c) => c === wild);
  if (m.kind === 4) return m.cards.toSorted((a, b) => (strength(b, level) === m.key) - (strength(a, level) === m.key) || (a === wild) - (b === wild) || a - b);
  if (![5, 6, 7, 9].includes(m.kind)) return [...inOrder(natural, level), ...wilds];
  const each = { 5: 1, 6: 2, 7: 3, 9: 1 }[m.kind], length = m.cards.length / each, out = [];
  for (let i = length - 1; i >= 0; i--) {
    const rank = (m.key - i + 13) % 13, own = natural.filter((c) => c >> 2 === rank);
    out.push(...own, ...wilds.splice(0, each - own.length));
  }
  return [...out, ...wilds];
}
const minis = (cards, level, lap) =>
  `<div class="cards" ${lap ? `style="--lap:${lap}px"` : ''}>${cards.map((c) => `<span class="mini${c === wildOf(level) ? ' wild' : ''}">${face(c)}</span>`).join('')}</div>`;
const label = (m, level) => (m.kind === PASS ? 'Pass' : `${cap(moveName(m, level))}: ${m.cards.map(cardName).join(', ')}`);

// ---- Game state ----

/** kind: practice, match, retry (a position taken from a review) or drill. setup.pos is where log starts. */
let G = null;
let pos = null, advice = null, trick = [], picked = new Set(), readings = [], choice = null, groups = null;
let run = 0; // increases whenever another game or position takes over; older async work then stops
let busy = false, hintAt = -1, note = null, review = null, result = null;
let byPlays = false;

const pace = () => PACE[settings.speed] * (pos.left[0] === 0 ? 0.45 : 1);
const live = (r) => r === run;
const autoPass = () => advice.moves.length === 1 && advice.moves[0].kind === PASS && settings.autopass && G.kind !== 'drill';
const myTurn = () => pos && !pos.done && pos.current === 0 && advice && !busy && !G.answered && !autoPass();

/** What to show in front of each seat when a position starts mid-trick. */
function trickOf(p) {
  if (!p.last) return [];
  const out = [{ seat: p.lastPlayer, move: p.last }];
  for (let s = (p.lastPlayer + 1) % 4; s !== p.current; s = (s + 1) % 4) if (p.left[s]) out.push({ seat: s, move: { kind: PASS, key: 0, cards: [] } });
  return out;
}
function follow(seat, move, next) {
  if (trick.over) trick = [];
  trick = [...trick.filter((t) => t.seat !== seat), { seat, move, fresh: true }];
  trick.over = !next.last || next.done;
  pos = next;
}

async function open(game) {
  const r = ++run;
  G = { log: [], decisions: [], firsts: {}, hints: [], ...game };
  [advice, picked, review, result, note, groups, hintAt, choice, readings] = [null, new Set(), null, null, null, null, -1, null, []];
  busy = true;
  const nets = [...new Set(['v6', G.foes, G.partner].filter(Boolean))];
  await Promise.all(nets.map((n) => main.net(n)));
  if (!live(r)) return;
  // Replay the log so that the last trick and the past decisions are known again.
  const log = G.log;
  const from = await main.call('set', { pos: G.setup.pos });
  if (!live(r)) return;
  pos = from;
  trick = trickOf(pos);
  for (const [i, move] of log.entries()) {
    const seat = pos.current;
    if (seat === 0) {
      const a = await main.call('advise', { net: 'v6', move });
      if (!live(r)) return;
      if (a.moves.length > 1) {
        G.decisions.push(decision(i, a));
        G.firsts[i] ??= G.decisions.at(-1);
      }
    }
    const next = await main.call('play', { move });
    if (!live(r)) return;
    follow(seat, move, next);
  }
  busy = false;
  trick.forEach((t) => (t.fresh = false));
  keep();
  show();
  loop(r);
}
const decision = (at, a) => ({ at, advice: a, grade: gradeOf(a), theme: themeOf(pos, a.moves), pos, hinted: G.hints.includes(at) });

async function loop(r) {
  while (live(r) && !pos.done && !G.answered) {
    if (pos.current === 0) {
      const a = await main.call('advise', { net: 'v6' });
      if (!live(r)) return;
      advice = a;
      if (autoPass()) {
        draw();
        await wait(pace());
        if (live(r) && advice === a) await commit(a.moves[0], true);
        return;
      }
      if (byPlays) await regroup();
      return draw();
    }
    draw();
    const t = Date.now(), seat = pos.current, net = seat === 2 ? G.partner : G.foes;
    const out = await main.call('bot', { net, tau: 0, seed: newSeed() });
    await wait(Math.max(0, pace() - (Date.now() - t)));
    if (!live(r)) return;
    G.log.push(out.move);
    follow(seat, out.move, out.pos);
    keep();
  }
  if (live(r) && pos.done) finish(r);
}

async function commit(move, forced) {
  const r = run, before = pos;
  if (busy) return;
  busy = true;
  try {
    const a = await main.call('advise', { net: 'v6', move });
    if (!live(r)) return;
    const d = a.moves.length > 1 ? decision(G.log.length, a) : null;
    if (d) {
      d.pos = before;
      G.decisions.push(d);
      G.firsts[d.at] ??= d;
    }
    const next = await main.call('play', { move });
    if (!live(r)) return;
    G.log.push(move);
    follow(0, move, next);
    [advice, picked, readings, choice, hintAt, groups] = [null, new Set(), [], null, -1, null];
    note = !d ? (forced ? { text: 'Nothing you hold beats that, so you passed.' } : null) : feedback(d);
    busy = false;
    if (G.kind === 'drill') return answered(d);
    keep();
    if (byPlays) await regroup();
    loop(r);
  } catch (e) {
    busy = false;
    note = { text: `That did not go through: ${e.message}.` };
    draw();
  }
}

function feedback(d) {
  if (!settings.coach || G.kind === 'drill') return null;
  const { moves, yours } = d.advice, you = moves[yours], best = moves[0], level = d.pos.level;
  if (d.grade === 'best') return { good: 'Best play.', text: '' };
  if (d.grade === 'good') return { good: 'Good play.', text: `v6 is split between this and ${playText(best, level)}.` };
  return { bad: `v6 would ${best.kind === PASS ? 'pass' : `play ${playText(best, level)}`}.`, text: explain(d.pos, you, best, d.advice), back: true };
}

/** Go back to the last decision, keeping the first answer for the record. */
async function takeBack() {
  if (G.kind === 'drill' || !G.decisions.length) return;
  const d = G.decisions.pop();
  G.undone = true;
  G.log = G.log.slice(0, d.at);
  await reopen();
}
async function reopen() {
  const { setup, log, firsts, hints, ...rest } = G;
  await open({ ...rest, setup, log, firsts, hints, decisions: [], answered: false });
  keep();
}

function keep() {
  if (G.kind === 'drill' || G.kind === 'retry') return;
  const { kind, setup, log, foes, partner, match, hints, undone, recorded, seed, start } = G;
  store.saveGame({ kind, setup, log, foes, partner, match, hints, undone, recorded, seed, start });
}

// ---- Starting hands ----

const freshMatch = () => ({ levels: [0, 0], declarer: 0, fails: [0, 0], winner: null, order: null, hand: 1 });

async function deal({ kind = settings.mode, match, seed = newSeed(), level, start } = {}) {
  const { foes, partner } = settings;
  store.saveSettings();
  const r = ++run;
  busy = true;
  if (kind === 'practice') {
    level ??= settings.level === 'random' ? Math.floor(Math.random() * 13) : +settings.level;
    const setup = await main.call('deal', { seed, level });
    if (live(r)) open({ kind, setup, foes, partner, seed, start: { level } });
    return;
  }
  match ??= freshMatch();
  start ??= { seed, level: match.levels[match.declarer], ...(match.order ? { order: match.order } : {}) };
  let setup = await main.call('deal', start);
  if (!live(r)) return;
  if (setup.options.length && start.back === undefined) {
    start = { ...start, back: await askReturn(setup, start.level) };
    setup = await main.call('deal', start);
    if (!live(r)) return;
  }
  open({ kind, setup, foes, partner, match, seed: start.seed, start });
  if (match.order) {
    note = setup.tributes.length
      ? { text: setup.tributes.map((t) => `${SEATS[t.giver]} paid a ${cardName(t.paid)} to ${t.receiver ? SEATS[t.receiver] : 'you'} and got back a ${cardName(t.back)}.`).join(' ') }
      : { text: 'No tribute: the losing side holds both big jokers.' };
  }
}

function askReturn(setup, level) {
  const got = setup.tributes.find((t) => t.receiver === 0);
  // Your hand as it stands when you choose: the tribute is in, nothing is returned yet.
  const hand = inOrder([...setup.pos.hands[0], got.back], level), can = new Set(setup.options);
  let back = got.back;
  return new Promise((done) => {
    const render = () => {
      $('dialog').innerHTML = `<h2>${SEATS[got.giver]} pays you a ${cardName(got.paid)}</h2>
        <p class="dim">Give one card back, 10 or lower. The marked card breaks up the least. ${got.giver === 2 ? '' : 'It goes to an opponent, who will know you know it.'}</p>
        <div class="give">${hand.map((c) => `<button class="mini${c === wildOf(level) ? ' wild' : ''}" data-c="${c}" ${can.has(c) ? '' : 'disabled style="opacity:.45"'} aria-label="${cardName(c)}" aria-pressed="${c === back}">${face(c)}</button>`).join('')}</div>
        <button class="btn main" id="give-ok">Give ${cardName(back)}</button>`;
      $('dialog').querySelectorAll('[data-c]').forEach((b) => (b.onclick = () => { back = +b.dataset.c; render(); }));
      $('give-ok').onclick = () => { $('dialog').oncancel = null; $('dialog').close(); done(back); };
    };
    render();
    $('dialog').oncancel = (e) => e.preventDefault();
    $('dialog').showModal();
  });
}

// ---- End of a hand ----

const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;

async function finish(r) {
  const winner = pos.margin > 0 ? 0 : 1, gain = Math.abs(pos.margin);
  result = { margin: pos.margin, gain, winner, par: null };
  if (G.kind === 'match') G.next = { ...advance(G.match, winner, gain), order: pos.order, hand: G.match.hand + 1 };
  draw();
  await lab.net('v6');
  if (!live(r)) return;
  const [, margins] = await lab.call('batch', [['set', { pos: G.setup.pos }], ['par', { net: 'v6', n: 40, seed: G.seed % 1e9 }]]);
  if (!live(r)) return;
  result.par = mean(margins);
  if (G.kind !== 'retry' && !G.recorded) {
    G.recorded = true;
    const tags = {};
    const own = Object.values(G.firsts).length ? Object.values(G.firsts) : G.decisions;
    for (const d of own.filter((x) => !x.hinted)) {
      const t = (tags[d.theme] ??= [0, 0]);
      t[0]++;
      t[1] += d.grade === 'best' || d.grade === 'good';
    }
    store.addRecord({ k: 'hand', foes: G.foes, m: pos.margin, par: +result.par.toFixed(2), undone: !!G.undone, tags });
    keep();
  }
  draw();
}

/** Replay doubtful moves against v6's choice in the same sampled deals. */
async function checkAll(r) {
  await lab.net('v6');
  for (const d of G.decisions.filter((x) => x.grade === 'doubt')) {
    if (d.cost) continue; // done, or another call is on it
    d.cost = { mean: 0, error: 0, n: 0, done: false };
    const { moves, yours } = d.advice, gaps = [];
    for (let i = 0; i < 6; i++) {
      const [, rows] = await lab.call('batch', [
        // Set and check together: the lab may be working on another position in between.
        ['set', { pos: d.pos }], ['check', { net: 'v6', seed: G.seed % 1e6 + d.at * 97 + i, worlds: 25, moves: [moves[0], moves[yours]] }],
      ]);
      if (!live(r)) { delete d.cost; return; }
      gaps.push(...rows.map(([a, b]) => a - b));
      const m = mean(gaps);
      d.cost = { mean: m, error: Math.sqrt(mean(gaps.map((g) => (g - m) ** 2)) / gaps.length), n: gaps.length, done: i === 5 };
      if (review || G.answered) drawPanel();
    }
  }
}
const isMistake = (d) => d.cost?.done && d.cost.mean > 0.1 && d.cost.mean > 2 * d.cost.error;

// ---- Drills ----

const DRILLS = [
  ['mix', 'Mixed', 'A bit of everything.'],
  ['lead', 'Leading', 'You have the lead and plenty of cards. What goes first?'],
  ['beat', 'Beat or pass', 'An opponent played and you can beat it. Should you?'],
  ['bomb', 'Bomb or wait', 'Only a bomb beats this play.'],
  ['danger', 'Someone is nearly out', 'An opponent has 1 or 2 cards left.'],
  ['partner', "Your partner's play", 'Take over, or let it stand?'],
  ['endgame', 'Endgames', '24 cards or fewer left at the table.'],
  ['count', 'Count your plays', 'How few plays does the hand need?'],
];
const drill = { kind: 'mix', done: 0, right: 0, streak: 0 };

async function nextDrill(kind = drill.kind) {
  if (kind !== drill.kind) Object.assign(drill, { kind, done: 0, right: 0, streak: 0 });
  const r = ++run, seed = newSeed();
  busy = true;
  const pool = ['lead', 'beat', 'bomb', 'danger', 'partner', 'endgame'];
  const real = kind === 'mix' ? pool[Math.floor(Math.random() * pool.length)] : kind;
  let spot;
  if (real === 'count') spot = countSpot();
  else {
    await main.net('v6');
    for (let i = 0; !spot && i < 5; i++) spot = await main.call('drill', { net: 'v6', kind: real, seed: seed + i }).catch(() => null);
  }
  if (!live(r)) return;
  history.replaceState(null, '', '#play');
  await open({ kind: 'drill', drill: real, setup: { pos: spot }, foes: 'v6', partner: 'v6', seed });
}
function countSpot() {
  const deck = [...Array(108).keys()].map((i) => i >> 1);
  for (let i = 107; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  // Two or three ranks held often, so that there is something to plan.
  const n = 10 + Math.floor(Math.random() * 6), low = Math.floor(Math.random() * 6);
  const near = deck.filter((c) => c < 52 && c >> 2 >= low && c >> 2 < low + 7), hand = near.slice(0, n);
  const none = [[], [], [], []];
  return { hands: [hand.sort((a, b) => a - b), [], [], []], known: none, played: none, left: [n, 9, 9, 9], level: Math.floor(Math.random() * 13), declarer: 0,
    current: 0, last: null, lastPlayer: 0, recent: [null, null, null, null], passes: 0, order: [0, 0, 0, 0], finished: 0, done: false };
}
function score(ok, close) {
  drill.done++;
  drill.right += ok;
  drill.streak = ok ? drill.streak + 1 : close ? drill.streak : 0;
  store.addRecord({ k: 'drill', d: G.drill, ok: +ok });
}
function answered(d) {
  G.answered = d;
  if (d) score(d.grade === 'best' || d.grade === 'good', d.grade === 'fine');
  draw();
  if (d?.grade === 'doubt') checkAll(run);
}
async function answerCount(n) {
  const a = await main.call('arrange', { seat: 0 });
  G.answered = { count: n, right: a.plays - a.bombs, ...a };
  score(n === a.plays - a.bombs);
  byPlays = true;
  groups = a.groups;
  draw();
  byPlays = false;
}

// ---- Picking cards ----

/** Every held card with its own id, so that the two copies of a card can be told apart. */
function held(p = pos) {
  const seen = {};
  return inOrder(p.hands[0], p.level).map((c) => ({ c, id: c * 2 + (seen[c] = (seen[c] ?? -1) + 1) }));
}
const pickedCards = () => [...picked].map((id) => id >> 1).sort((a, b) => a - b);

async function pick(ids, keepHint) {
  picked = ids;
  if (!keepHint) hintAt = -1;
  choice = null;
  drawHand();
  const cards = pickedCards(), r = run;
  const found = cards.length ? await main.call('read', { cards }).catch(() => []) : [];
  if (!live(r) || cards.join() !== pickedCards().join()) return;
  readings = found.sort((a, b) => b.ok - a.ok || b.kind - a.kind || b.key - a.key);
  drawActions();
}
const chosen = () => { const ok = readings.filter((m) => m.ok); return ok[Math.min(choice ?? 0, ok.length - 1)]; };

function selectMove(m) {
  const mine = held(), ids = new Set();
  for (const c of m.cards) ids.add(mine.find((x) => x.c === c && !ids.has(x.id)).id);
  return ids;
}
async function hint() {
  if (!myTurn()) return;
  const good = advice.moves.filter((m, i) => i === 0 || m.p >= 0.04).slice(0, 4), at = G.log.length;
  if (!G.hints.includes(at)) G.hints.push(at);
  hintAt = (hintAt + 1) % good.length;
  const m = good[hintAt], first = good[0];
  note = hintAt === 0
    ? { good: `v6 would ${m.kind === PASS ? 'pass' : `play ${playText(m, pos.level)}`}`, text: `(${Math.round(m.p * 100)}% sure). ${why(m)}` }
    : { good: `Next choice: ${playText(m, pos.level)}`, text: `(${Math.round(m.p * 100)}%). ${explain(pos, m, first, advice)}` };
  await pick(m.kind === PASS ? new Set() : selectMove(m), true);
  draw();
}
/** Why v6's move makes sense, by comparing it with the obvious alternative. */
function why(m) {
  const other = m.kind === PASS ? advice.moves.find((x) => x.kind !== PASS) : pos.last ? advice.moves.find((x) => x.kind === PASS) : null;
  if (other && other !== m) return explain(pos, other, m, advice);
  const left = m.plays - m.bombs;
  return left <= 0 ? 'After it you have no more plays than bombs.' : `It leaves you ${left} ${left === 1 ? 'play' : 'plays'} from done, after subtracting bombs.`;
}
async function regroup() { groups = pos.left[0] ? (await main.call('arrange', { seat: 0 })).groups : []; }

// ---- Drawing ----

function show() {
  const page = location.hash.slice(1) || 'play';
  const onTable = !['drills', 'progress', 'guide'].includes(page);
  document.querySelectorAll('nav a').forEach((a) => {
    const here = a.hash.slice(1) === (onTable ? (G?.kind === 'drill' ? 'drills' : 'play') : page);
    if (here) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  $('loading').hidden = true;
  $('table').hidden = !onTable;
  $('page').hidden = onTable;
  if (onTable) draw(); else drawPage(page);
}
const go = (page) => { if (location.hash.slice(1) !== page) history.replaceState(null, '', `#${page}`); show(); };

function draw() {
  if (!G || !pos || $('table').hidden) return;
  drawBar();
  drawSeats();
  drawPanel();
  drawHand();
  drawActions();
}

const shownPos = () => (review ? G.decisions[review.at].pos : pos);
const shownTrick = () => (review ? trickOf(shownPos()) : trick);

function drawBar() {
  const m = G.match;
  $('bar').innerHTML = G.kind === 'drill'
    ? `<span><b>${THEMES[G.drill] || DRILLS.find((d) => d[0] === G.drill)[1]}</b> ${drill.done ? `${drill.right} of ${drill.done} right${drill.streak > 1 ? `, ${drill.streak} in a row` : ''}` : ''}</span><button id="leave">End drill</button>`
    : `<span>${G.kind === 'match' ? `<b>You ${RANKS[m.levels[0]]}, them ${RANKS[m.levels[1]]}</b> Hand ${m.hand}` : G.kind === 'retry' ? '<b>Trying again</b> Not counted' : `<b>Practice hand</b> ${levelName(G.foes)} opponents`}</span><button id="new">New game</button>`;
  if ($('leave')) $('leave').onclick = async () => { go('drills'); };
  if ($('new')) $('new').onclick = newGame;
}

function drawSeats() {
  const p = shownPos(), t = shownTrick(), level = p.level, wide = innerWidth >= 760;
  const count = G.drill === 'count';
  $('felt').hidden = count || (!!$('panel').textContent && innerWidth < 760 && result && !review);
  for (const s of [0, 1, 2, 3]) {
    const last = t.find((x) => x.seat === s), out = p.left[s] === 0, place = p.order.slice(0, p.done ? 4 : p.finished).indexOf(s);
    const wins = p.last ? p.lastPlayer === s : false, reveal = p.done && p.left[s] > 0 && !review;
    let shown = '';
    if (reveal && s) shown = minis(inOrder(p.hands[s], level), level, lapFor(p.left[s], s, wide));
    else if (last) {
      shown = last.move.kind === PASS ? '<p>Pass</p>'
        : `${minis(tableOrder(last.move, level), level, lapFor(last.move.cards.length, s, wide))}${last.move.kind >= BOMB || last.move.kind >= 4 ? `<p>${cap(moveName(last.move, level))}</p>` : ''}`;
    }
    const old = last && last.move.kind !== PASS && !wins && !reveal, bang = last?.fresh && last.move.kind >= BOMB;
    const who = `<div class="who"><img src="seals/${['rabbit', 'tiger', 'ox', 'snake'][s]}.svg" alt="" draggable="false"><div><span>${SEATS[s]}${s === 2 ? ', your partner' : ''}</span><b class="${p.left[s] <= 5 && !out ? 'low' : ''}">${out ? ['1st', '2nd', '3rd', '4th'][place] ?? 'Out' : p.left[s] + (p.left[s] === 1 ? ' card' : ' cards')}</b></div></div>`;
    const seat = $(`seat${s}`);
    seat.className = `seat${p.current === s && !p.done ? ' turn' : ''}${out ? ' out' : ''}`;
    const html = `${s ? who : ''}<div class="shown${old ? ' old' : ''}${last?.fresh ? ' new' : ''}${bang ? ' bang' : ''}">${shown}</div>`;
    // Leave a seat alone when nothing changed, so that its animation does not run twice.
    if (seat.dataset.html !== html) { seat.innerHTML = html; seat.dataset.html = html; }
    if (last) last.fresh = false;
  }
  $('middle').innerHTML = `<span class="lv">${RANKS[level]}</span>is high<br>${RANKS[level]} of hearts is wild`;
}
function lapFor(n, seat, wide) {
  const short = innerHeight <= 800, w = wide ? (short ? 44 : 56) : 38, usual = wide ? (short ? 20 : 26) : 19;
  const room = wide ? (seat % 2 ? 330 : 440) : seat % 2 ? Math.min(180, innerWidth * 0.36) : innerWidth - (seat === 2 ? 190 : 32);
  return -Math.max(usual, w - Math.floor((room - w) / Math.max(1, n - 1)));
}

function drawHand() {
  const p = shownPos(), level = p.level, box = $('hand'), W = box.clientWidth, wide = innerWidth >= 760;
  const mine = held(p), left = new Map(mine.map((x) => [x.id, x]));
  let columns;
  if (groups && (byPlays || G.answered?.groups) && !review) {
    columns = groups.map((m) => ({ all: true, name: m.kind >= BOMB ? 'bomb' : '', cards: tableOrder(m, level).map((c) => { const x = [...left.values()].find((y) => y.c === c); if (x) left.delete(x.id); return x; }).filter(Boolean) }));
    // Bombs last, on the strong side of the hand.
    columns = [...columns.filter((c) => !c.name).reverse(), ...columns.filter((c) => c.name)];
  } else {
    const by = new Map();
    for (const x of mine) { const k = strength(x.c, level); by.set(k, [...(by.get(k) ?? []), x]); }
    columns = [...by.values()].map((cards) => ({ cards: cards.toSorted((a, b) => (b.c === wildOf(level)) - (a.c === wildOf(level)) || a.id - b.id), all: cards.length > 1, name: '' }));
  }
  if (!mine.length || (result && !review)) { box.style.height = '0'; box.innerHTML = ''; return; }
  const short = wide && innerHeight <= 800;
  const cw = short ? 72 : wide ? 84 : 52, ch = short ? 92 : wide ? 112 : 70, tall = Math.max(...columns.map((c) => c.cards.length));
  const strip = Math.min(wide ? 32 : 25, (innerHeight * (wide ? 0.34 : 0.3) - ch) / Math.max(1, tall - 1));
  const rows = Math.max(tall, Math.min(innerHeight < 740 ? 3 : 5, Math.ceil(G.setup.pos.left[0] / 6)));
  const step = Math.min(wide ? 88 : 56, (W - cw) / Math.max(1, columns.length - 1)), width = step * (columns.length - 1) + cw;
  const x0 = (W - width) / 2, lift = 10, H = lift + ch + strip * (rows - 1) + 34;
  box.style.height = `${H}px`;
  box.style.setProperty('--rank', short ? '22px' : wide ? '27px' : step < 25 ? '17px' : '19px');
  box.style.setProperty('--suit', short ? '14px' : wide ? '17px' : '11px');
  box.style.setProperty('--pad', short ? '4px' : wide ? '6px' : '3px');
  const you = review ? new Set(moveIds(G.decisions[review.at])) : picked;
  const active = document.activeElement?.dataset?.id;
  box.innerHTML = columns.map((col, i) => {
    const x = x0 + i * step, n = col.cards.length;
    return col.cards.map((card, j) => {
      const on = you.has(card.id), y = lift + strip * (rows - n + j) - (on ? 8 : 0);
      return `<button class="card${card.c === wildOf(level) ? ' wild' : ''}" data-id="${card.id}" aria-label="${cardName(card.c)}" aria-pressed="${on}" style="width:${cw}px;height:${ch}px;transform:translate(${x}px,${y}px)">${face(card.c)}</button>`;
    }).join('') + (col.all && !review && !G.answered ? `<button class="all" data-col="${col.cards.map((c) => c.id).join()}" style="left:${x}px;width:${Math.max(24, Math.min(cw, step))}px" aria-label="Pick all ${n}">${col.name || `×${n}`}</button>` : '');
  }).join('');
  if (active) box.querySelector(`[data-id="${active}"]`)?.focus({ preventScroll: true });
}
const moveIds = (d) => { const mine = held(d.pos), ids = []; for (const c of d.advice.moves[d.advice.yours].cards) ids.push(mine.find((x) => x.c === c && !ids.includes(x.id)).id); return ids; };

function drawActions() {
  const mine = myTurn(), can = mine && chosen(), over = pos.done, hide = !!(over || review || G.answered || G.drill === 'count');
  $('actions').hidden = $('line').hidden = $('coach').hidden = $('choices').hidden = hide;
  $('mine').style.display = hide && !review && result ? 'none' : '';
  drawCounter();
  if (hide) return;
  const level = pos.level, passes = mine && advice.moves.some((m) => m.kind === PASS);
  $('status').textContent = !mine
    ? pos.current === 0 ? (advice ? 'Nothing beats that' : 'Your turn') : `${SEATS[pos.current]} is thinking`
    : picked.size && !can
      ? !readings.length ? 'Not a play yet' : pos.last && readings.every((m) => m.kind !== pos.last.kind && m.kind < BOMB) ? `Beat ${playText(pos.last, level)}` : 'Too low'
      : advice.moves.length === 1 ? 'Nothing beats that. Pass.' : pos.last ? `Beat ${pos.lastPlayer === 2 ? "Ox's " : ''}${pos.lastPlayer === 2 ? moveName(pos.last, level) : playText(pos.last, level)}, or pass` : 'Your lead';
  $('clear').hidden = !picked.size;
  $('pass').disabled = !passes;
  $('go').disabled = !can;
  $('go').textContent = can ? cap(moveName(can, level)) : 'Play';
  $('hint').disabled = !mine;
  $('undo').hidden = G.kind === 'drill';
  $('undo').disabled = !G.decisions.length;
  $('sort').setAttribute('aria-pressed', byPlays);
  const ok = readings.filter((m) => m.ok);
  $('choices').innerHTML = ok.length > 1 ? ok.map((m, i) => `<button aria-pressed="${m === can}" data-i="${i}">${cap(moveName(m, level))}</button>`).join('') : '';
  $('choices').querySelectorAll('button').forEach((b) => (b.onclick = () => { choice = +b.dataset.i; drawActions(); }));
  $('coach').innerHTML = note ? `${note.good ? `<b>${note.good}</b> ` : ''}${note.bad ? `<b class="bad">${note.bad}</b> ` : ''}${note.text}${note.back ? ' <button id="back">Take back</button>' : ''}` : '';
  if ($('back')) $('back').onclick = takeBack;
}

function drawCounter() {
  const on = settings.counter && G.drill !== 'count' && !(result && !review);
  $('counter').hidden = !on;
  if (!on) return;
  const p = shownPos(), n = unseen(p), names = [...RANKS, `${RANKS[p.level]}`, 'jk', 'JK'];
  $('counter').innerHTML = n.map((k, i) => (i === p.level ? '' : `<div class="${k ? '' : 'zero'}"><span>${names[i]}</span><b>${k}</b></div>`)).join('');
  $('counter').style.gridTemplateColumns = 'repeat(15, minmax(0, 1fr))';
  $('counter').title = 'Cards you have not seen yet';
}

function options(d, most = 3) {
  const { moves, yours } = d.advice, level = d.pos.level, list = moves.slice(0, most).filter((m, i) => i === 0 || i === yours || m.p >= 0.03);
  if (yours >= most) list.push(moves[yours]);
  return `<div class="opts">${list.map((m) => {
    const you = m === moves[yours];
    return `<div class="opt${you ? ' you' : ''}">${m.kind === PASS ? '<b class="cards">Pass</b>' : minis(tableOrder(m, level), level, -Math.max(16, 38 - Math.floor(170 / m.cards.length)))}<b>${you ? 'You' : ''}${you && m === moves[0] ? ' and v6' : m === moves[0] ? 'v6' : ''}</b><em>${m.p < 0.005 ? 'under 1%' : `${Math.round(m.p * 100)}%`}</em><div class="meter"><i style="width:${Math.max(1, m.p * 100)}%"></i></div></div>`;
  }).join('')}</div>`;
}
function verdict(d) {
  const you = d.advice.moves[d.advice.yours], best = d.advice.moves[0], { cost } = d;
  const head = { best: 'Best play', good: 'Good play', fine: 'Playable, but not the first choice', doubt: isMistake(d) ? 'Mistake' : cost?.done ? 'Unusual, but no clear loss' : 'v6 would hardly ever do this' }[d.grade];
  const reason = d.grade === 'best' ? '' : d.grade === 'good' ? 'v6 often plays it too.' : explain(d.pos, you, best, d.advice);
  const price = !cost ? (d.grade === 'doubt' ? 'Playing both moves out to compare them.' : '') : !cost.done ? `Comparing in sampled deals: ${cost.n} of 150.`
    : isMistake(d) ? `Costs about ${cost.mean.toFixed(2)} levels (±${cost.error.toFixed(2)}), over ${cost.n} sampled deals.` : `Difference: ${signed(-cost.mean, 2)} levels (±${cost.error.toFixed(2)}) over ${cost.n} sampled deals.`;
  return { head, reason, price };
}

function drawPanel() {
  const box = $('panel'), a = G.answered;
  let html = '';
  if (G.drill === 'count' && !a) {
    html = `<h2>How few plays does this hand need?</h2><p class="dim">Count every bomb as minus one. ${RANKS[pos.level]} of hearts is wild. If you see 5 plays and 1 bomb, answer 4.</p><div class="row">${[-1, 0, 1, 2, 3, 4, 5, 6, 7, 8].map((n) => `<button class="btn" data-n="${n}">${n < 0 ? '−1' : n}</button>`).join('')}</div>`;
  } else if (G.drill === 'count') {
    html = `<h2>${a.count === a.right ? `Right, ${a.right}` : `It is ${a.right < 0 ? '−1' : a.right}, not ${a.count < 0 ? '−1' : a.count}`}</h2><p>${a.plays} ${a.plays === 1 ? 'play' : 'plays'}${a.bombs ? ` and ${a.bombs} ${a.bombs === 1 ? 'bomb' : 'bombs'}` : ', no bombs'}. A triple takes a pair with it as a full house. Your cards below are split that way.</p><div class="row"><button class="btn main" id="next">Next hand</button></div>`;
  } else if (a) {
    const v = verdict(a);
    html = `<h2>${v.head}</h2>${v.reason ? `<p>${v.reason}</p>` : ''}${v.price ? `<p class="dim">${v.price}</p>` : ''}${options(a)}<div class="row"><button class="btn main" id="next">Next spot</button><button class="btn" id="playon">Play it out</button></div>`;
  } else if (review) {
    const d = G.decisions[review.at], v = verdict(d);
    html = `<div style="display:flex;justify-content:space-between;align-items:start;gap:12px"><h2>${v.head}</h2><button class="text" id="close">Close</button></div>
      ${v.reason ? `<p>${v.reason}</p>` : ''}${v.price ? `<p class="dim">${v.price}</p>` : ''}
      <div class="moves" role="group" aria-label="Your decisions">${G.decisions.map((x, i) => `<button data-at="${i}" class="${isMistake(x) ? 'bad' : x.grade === 'doubt' && !x.cost?.done ? 'doubt' : ''}" aria-pressed="${i === review.at}" aria-label="Decision ${i + 1}${isMistake(x) ? ', mistake' : ''}">${i + 1}</button>`).join('')}</div>
      ${options(d)}<div class="row"><button class="btn main" id="retry">Try again from here</button></div>`;
  } else if (result) {
    const { margin, gain, winner, par } = result, order = pos.order, next = G.next;
    const good = G.decisions.filter((d) => d.grade === 'best' || d.grade === 'good').length;
    const doubt = G.decisions.filter((d) => d.grade === 'doubt').length;
    const diff = par === null ? 0 : margin - par;
    html = `<h2>${next?.winner != null ? (next.winner === 0 ? 'You win the match' : 'They win the match') : `${winner === 0 ? 'You win' : 'They win'} ${gain} ${gain === 1 ? 'level' : 'levels'}`}</h2>
      <p>${order.map((s, i) => `${['1st', '2nd', '3rd', '4th'][i]} ${SEATS[s]}`).join(', ')}.${next && next.winner == null ? ` Next hand is played at ${RANKS[next.levels[next.declarer]]}.` : ''}</p>
      <p class="dim">${par === null ? 'Working out what these cards were worth.' : `With v6 in every seat, your side averages ${signed(par)} levels on this deal. You got ${signed(margin, 0)}, ${Math.abs(diff) < 0.5 ? 'about what the cards were worth' : diff > 0 ? 'better than the cards' : 'less than the cards'}.`}</p>
      ${G.decisions.length ? `<p>${good} of your ${G.decisions.length} choices matched v6${doubt ? `, and ${doubt} ${doubt === 1 ? 'is' : 'are'} worth a look` : ''}.</p>` : ''}
      <div class="row"><button class="btn main" id="again">${G.kind === 'match' ? (next?.winner != null ? 'New match' : 'Next hand') : G.kind === 'retry' ? (G.from ? 'Back to the hand' : 'Next spot') : 'Next hand'}</button>
      ${G.decisions.length ? '<button class="btn" id="review">Review my plays</button>' : ''}<button class="btn" id="same">Same cards again</button></div>`;
  }
  box.hidden = !html;
  box.innerHTML = html;
  const on = (id, f) => { if ($(id)) $(id).onclick = () => { if (!busy) f(); }; };
  box.querySelectorAll('[data-n]').forEach((b) => (b.onclick = () => answerCount(+b.dataset.n)));
  box.querySelectorAll('[data-at]').forEach((b) => (b.onclick = () => { review.at = +b.dataset.at; draw(); }));
  box.querySelector('.moves [aria-pressed=true]')?.scrollIntoView({ block: 'nearest', inline: 'center' });
  on('next', () => nextDrill());
  on('playon', () => open({ kind: 'retry', setup: G.setup, log: G.log, foes: 'v6', partner: 'v6', seed: G.seed, from: null }));
  on('close', () => { review = null; draw(); });
  on('retry', () => { const d = G.decisions[review.at]; open({ kind: 'retry', setup: G.setup, log: G.log.slice(0, d.at), foes: G.foes, partner: G.partner, seed: G.seed, from: G.kind === 'retry' ? G.from : G }); });
  on('again', () => {
    if (G.kind === 'match') deal({ kind: 'match', match: G.next.winner == null ? G.next : undefined });
    else if (G.kind === 'retry' && G.from) { const { from } = G; open({ ...from, decisions: [], next: undefined }); }
    else if (G.kind === 'retry') nextDrill();
    else deal({ kind: 'practice' });
  });
  on('review', () => {
    const first = G.decisions.findIndex((d) => d.grade === 'doubt');
    review = { at: Math.max(0, first) };
    draw();
    scrollTo({ top: 0 });
    checkAll(run);
  });
  // A replayed deal is for practice: the cards are known now, so it is not recorded.
  on('same', () => open({ kind: 'retry', setup: G.setup, foes: G.foes, partner: G.partner, seed: G.seed, from: G.kind === 'retry' ? G.from : G }));
}

// ---- Dialogs ----

const select = (id, value, list) => `<select id="${id}">${list.map(([v, name]) => `<option value="${v}" ${String(v) === String(value) ? 'selected' : ''}>${name}</option>`).join('')}</select>`;
function dialog(html) {
  $('dialog').oncancel = null;
  $('dialog').innerHTML = html;
  if (!$('dialog').open) $('dialog').showModal();
}
function newGame() {
  const bots = LEVELS.map(([v, n]) => [v, n]);
  dialog(`<h2>New game</h2>
    <label class="field"><span>Play<small>A match runs from level 2 to A, with tribute</small></span>${select('f-mode', settings.mode, [['practice', 'Single hands'], ['match', 'Full match']])}</label>
    <label class="field"><span>Opponents<small id="f-about"></small></span>${select('f-foes', settings.foes, bots)}</label>
    <label class="field"><span>Partner</span>${select('f-partner', settings.partner, bots)}</label>
    <label class="field" id="f-row"><span>Level card<small>For single hands</small></span>${select('f-level', settings.level, [['random', 'Random'], ...RANKS.map((r, i) => [i, r])])}</label>
    <div class="row"><button class="btn main" id="f-go">Deal</button><button class="btn" id="f-no">Cancel</button></div>`);
  $('f-mode').onchange = () => ($('f-row').hidden = $('f-mode').value === 'match');
  $('f-mode').onchange();
  const about = () => ($('f-about').textContent = cap(LEVELS.find((l) => l[0] === $('f-foes').value)[2]));
  $('f-foes').onchange = about;
  about();
  $('f-no').onclick = () => $('dialog').close();
  $('f-go').onclick = () => {
    Object.assign(settings, { mode: $('f-mode').value, foes: $('f-foes').value, partner: $('f-partner').value, level: $('f-level').value });
    $('dialog').close();
    go('play');
    deal();
  };
}
function openSettings() {
  const flag = (id, name, about) => `<label class="field"><span>${name}<small>${about}</small></span><input type="checkbox" id="s-${id}" ${settings[id] ? 'checked' : ''}></label>`;
  const tables = [['jade', '#0c3a2c'], ['ink', '#141416'], ['lacquer', '#4d1111'], ['porcelain', '#c3d0e4']];
  dialog(`<h2>Settings</h2>
    ${flag('coach', 'Coach', 'Comments on each move you make')}
    ${flag('counter', 'Card counter', 'Shows how many of each rank are still unseen')}
    ${flag('autopass', 'Pass for me', 'When nothing you hold can beat the play')}
    <label class="field"><span>Speed</span>${select('s-speed', settings.speed, Object.keys(PACE).map((k) => [k, cap(k)]))}</label>
    <div class="field"><span>Table</span><div class="swatches">${tables.map(([n, c]) => `<button data-t="${n}" aria-label="${cap(n)}" aria-pressed="${n === settings.table}"><i style="background:${c}"></i></button>`).join('')}</div></div>
    <p class="dim">Keys: 2 to 9, T, J, Q, K, A pick a rank. Enter plays, P passes, H hints, Z takes back, Backspace clears.</p>
    <div class="row"><button class="btn main" id="s-ok">Done</button></div>`);
  for (const id of ['coach', 'counter', 'autopass']) $(`s-${id}`).onchange = (e) => { settings[id] = e.target.checked; store.saveSettings(); draw(); };
  $('s-speed').onchange = (e) => { settings.speed = e.target.value; store.saveSettings(); };
  document.querySelectorAll('.swatches button').forEach((b) => (b.onclick = () => { settings.table = b.dataset.t; document.documentElement.dataset.table = settings.table; store.saveSettings(); openSettings(); }));
  $('s-ok').onclick = () => $('dialog').close();
}

// ---- Pages ----

function drawPage(page) {
  const box = $('page');
  box.innerHTML = page === 'drills' ? drillsPage() : page === 'progress' ? progressPage() : guidePage();
  box.querySelectorAll('[data-drill]').forEach((b) => (b.onclick = () => nextDrill(b.dataset.drill)));
}
const pct = (a, b) => `${Math.round((100 * a) / b)}%`;
function drillStats() {
  const out = {};
  for (const r of store.record()) if (r.k === 'drill') { const s = (out[r.d] ??= [0, 0]); s[0]++; s[1] += +r.ok; }
  return out;
}
function drillsPage() {
  const stats = drillStats(), all = Object.values(stats).reduce((a, b) => [a[0] + b[0], a[1] + b[1]], [0, 0]);
  return `<h2>One decision at a time</h2><p class="dim">Each spot comes from a hand v6 just played, where it is sure of the answer. Make your move, then see its choice and the reason.</p>
    <div class="picks">${DRILLS.map(([id, name, about]) => { const s = id === 'mix' ? all : stats[id]; return `<button class="pick" data-drill="${id}"><b>${name}</b><span>${about}</span><small>${s?.[0] ? `${pct(s[1], s[0])} right in ${s[0]}` : 'Not tried yet'}</small></button>`; }).join('')}</div>`;
}
function progressPage() {
  const rows = store.record(), hands = rows.filter((r) => r.k === 'hand'), clean = hands.filter((r) => !r.undone);
  if (!rows.length) return '<h2>Nothing recorded yet</h2><p class="dim">Finish a hand or answer a drill, and this page shows how often you agree with v6, how you do against what your cards were worth, and what to practise next.</p><div class="row"><a class="btn main" style="display:inline-grid;place-items:center;text-decoration:none" href="#play">Back to the table</a></div>';
  const tags = {};
  for (const r of hands) for (const [k, [n, ok]] of Object.entries(r.tags ?? {})) { if (!THEMES[k]) continue; const t = (tags[k] ??= [0, 0]); t[0] += +n; t[1] += +ok; }
  const themes = Object.entries(tags).filter(([, t]) => t[0] >= 3).sort((a, b) => a[1][1] / a[1][0] - b[1][1] / b[1][0]);
  const sum = (r) => Object.values(r.tags ?? {}).reduce((a, [n, ok]) => [a[0] + n, a[1] + ok], [0, 0]);
  const total = hands.map(sum).reduce((a, b) => [a[0] + b[0], a[1] + b[1]], [0, 0]);
  const last = hands.slice(-30).map(sum).filter((s) => s[0]);
  const over = clean.length ? clean.reduce((s, r) => s + r.m - r.par, 0) / clean.length : 0;
  const weak = themes.find(([, t]) => t[0] >= 10), stats = drillStats();
  const bar = ([k, [n, ok]], i) => `<div class="${i === 0 && ok < n ? 'weak' : ''}"><span>${THEMES[k] ?? DRILLS.find((d) => d[0] === k)?.[1] ?? ''}</span><u><i style="width:${(100 * ok) / n}%"></i></u><span>${pct(ok, n)} of ${n}</span></div>`;
  return `<h2>${total[0] ? `You match v6 on ${pct(total[1], total[0])} of choices` : 'Your drills so far'}</h2>
    ${hands.length ? `<div class="figs"><div><b>${hands.length}</b><span>${hands.length === 1 ? 'hand' : 'hands'} played</span></div>${clean.length ? `<div><b>${pct(clean.filter((r) => r.m > 0).length, clean.length)}</b><span>won, without take-backs</span></div><div><b>${signed(over, 2)}</b><span>levels a hand against what your cards were worth</span></div>` : ''}</div>` : ''}
    ${weak ? `<h3>Practise next: ${THEMES[weak[0]].toLowerCase()}</h3><p>This is where you and v6 differ most.</p><div class="row"><button class="btn main" data-drill="${weak[0]}">Start this drill</button></div>` : ''}
    ${themes.length ? `<h3>Choices that match v6, by situation</h3><div class="bars">${themes.map(bar).join('')}</div>` : ''}
    ${last.length > 1 ? `<h3>Your last ${last.length} hands</h3><div class="hist" role="img" aria-label="Share of choices matching v6 in each hand, oldest first">${last.map(([n, ok]) => `<i style="height:${(100 * ok) / n}%" title="${pct(ok, n)}"></i>`).join('')}</div><p class="dim">Share of choices matching v6, oldest first. The full height is 100%.</p>` : ''}
    ${Object.keys(stats).length ? `<h3>Drills</h3><div class="bars">${Object.entries(stats).sort((a, b) => a[1][1] / a[1][0] - b[1][1] / b[1][0]).map(bar).join('')}</div>` : ''}
    <p class="dim" style="margin-top:28px">Only your first try at each decision counts, and none where you asked for a hint. v6 is a strong bot, not a perfect one, so 100% is not the goal.</p>`;
}
const c = (text) => text.split(' ').map((x) => (x === 'sj' ? 52 : x === 'bj' ? 53 : RANKS.indexOf(x.slice(0, -1)) * 4 + 'dchs'.indexOf(x.at(-1))));
function guidePage() {
  const L = 5; // examples are at level 7
  const combo = ([name, about, cards]) => `<div><b>${name}</b><span>${about}</span>${minis(c(cards), L)}</div>`;
  return `<h2>How to play, and how to win</h2>
    <p>Guandan is played two against two, partners facing each other, with two decks: 27 cards each. Get rid of your cards before the other side does.</p>
    <h3>The rules in short</h3>
    <ul><li>The leader plays any combination. Others beat it with a higher one of the same shape, or a bomb, or pass. When all pass, the winner leads.</li>
    <li>If a player goes out and nobody beats their last play, their partner leads.</li>
    <li>First out wins for their side: 3 levels if their partner is second, 2 if third, 1 if last.</li>
    <li>Each hand has a level. That rank beats aces, and only jokers are higher. In straights and other runs it keeps its normal place.</li>
    <li>The two hearts of the level rank are <b>wild</b>. They stand for any card except a joker.</li>
    <li>A match runs from 2 to A. The winners' level is played next. To win, your side must be playing its own A, with your partner not last. After three failures at A you drop back to 2.</li>
    <li>In a match, last place pays first place their highest card (not a wild) and gets back a card of 10 or lower. If one side takes 1st and 2nd, both losers pay. Two big jokers on the paying side cancel it.</li></ul>
    <h3>Shapes, shown at level 7</h3>
    <div class="combo">${[
      ['Single', 'Then 7, small joker, big joker above the ace', '9s'], ['Pair', 'Two of a rank', 'Jd Js'], ['Three of a kind', 'Leads alone or with a pair', '8c 8h 8s'],
      ['Full house', 'Ranked by the three', '9d 9c 9s 4h 4s'], ['Straight', 'Five in a row. The ace can be low or high', '5d 6s 7c 8h 9h'], ['Three pairs in a row', 'Exactly three', '4d 4s 5c 5h 6d 6s'], ['Two triples in a row', 'Exactly two', '10d 10c 10s Jd Jh Js'],
    ].map(combo).join('')}</div>
    <h3>Bombs, from low to high</h3>
    <div class="combo">${[
      ['Four of a kind', 'More cards beat fewer', '3d 3c 3h 3s'], ['Five of a kind', 'Here with a wild', '6d 6c 6h 6s 7h'], ['Straight flush', 'Beats five of a kind, loses to six', '8s 9s 10s Js Qs'], ['Six or more of a kind', 'Up to ten, with wilds', '5d 5c 5h 5s 5s 5d'], ['Four jokers', 'Beats everything', 'sj sj bj bj'],
    ].map(combo).join('')}</div>
    <h3>Winning, from 600,000 hands of bot play</h3>
    <ol><li><b>Count plays, not cards.</b> Take the fewest plays that empty your hand and subtract your bombs. Each wasted play costs 0.3 to 0.4 levels.</li>
    <li><b>Beat an opponent only with a play you needed to make anyway.</b> Breaking up your hand to win a trick early is the most common leak.</li>
    <li><b>Be patient while everyone has lots of cards, ruthless once someone has 1 or 2.</b> The same bomb is a mistake early and close to automatic late.</li>
    <li><b>Lead low</b>, from cards that fit nothing else. High cards win the lead back.</li>
    <li><b>Never lead a single to an opponent with one card.</b> If you must, lead your highest.</li>
    <li><b>Leave your partner's play alone</b>, unless their card is low and yours saves a play. Never bomb your partner.</li>
    <li><b>Know when you cannot be stopped.</b> With the lead, count the bombs nobody can beat and the plays somebody could beat. If the second number is at most one more than the first, you go out whatever they do.</li></ol>
    <p class="dim">The last rule is proven. The others are measured on bots, with v6 as the strongest. It is not perfect: thinking ahead still beats it by about 0.1 levels a hand.</p>`;
}

// ---- Input ----

function bind() {
  const box = $('hand');
  let sweep = null;
  const cardAt = (e) => document.elementFromPoint(e.clientX, e.clientY)?.closest?.('#hand [data-id]');
  const locked = () => !G || review || G.answered || pos.done || busy || G.drill === 'count';
  const set = (id, on) => { const next = new Set(picked); if (on) next.add(id); else next.delete(id); if (next.size !== picked.size) pick(next); };
  box.addEventListener('pointerdown', (e) => {
    const card = cardAt(e);
    if (!card || locked() || e.button) return;
    e.preventDefault();
    const id = +card.dataset.id;
    sweep = { on: !picked.has(id) };
    box.setPointerCapture(e.pointerId);
    set(id, sweep.on);
  });
  box.addEventListener('pointermove', (e) => { const card = sweep && cardAt(e); if (card) set(+card.dataset.id, sweep.on); });
  for (const end of ['pointerup', 'pointercancel']) box.addEventListener(end, () => (sweep = null));
  box.addEventListener('click', (e) => {
    if (locked()) return;
    const all = e.target.closest('[data-col]'), card = e.target.closest('[data-id]');
    if (all) {
      const ids = all.dataset.col.split(',').map(Number), on = !ids.every((i) => picked.has(i)), next = new Set(picked);
      ids.forEach((i) => (on ? next.add(i) : next.delete(i)));
      pick(next);
    } else if (card && e.detail === 0) set(+card.dataset.id, !picked.has(+card.dataset.id)); // keyboard
  });
  const play = () => { const m = myTurn() && chosen(); if (m) commit({ kind: m.kind, key: m.key, cards: m.cards }); };
  const pass = () => { if (myTurn() && advice.moves.some((m) => m.kind === PASS)) commit({ kind: PASS, key: 0, cards: [] }); };
  // A click must not take the focus, or Enter would press that button again instead of playing.
  for (const id of ['mine', 'panel']) $(id).addEventListener('mousedown', (e) => e.preventDefault());
  $('go').onclick = play;
  $('pass').onclick = pass;
  $('hint').onclick = hint;
  $('undo').onclick = takeBack;
  $('clear').onclick = () => pick(new Set());
  $('sort').onclick = async () => { byPlays = !byPlays; if (byPlays) await regroup(); draw(); };
  $('open-settings').onclick = openSettings;
  addEventListener('hashchange', () => { if (G?.kind === 'drill' && location.hash === '#play' && !$('page').hidden) resume(); else show(); });
  // From a drill, Play goes back to the game.
  document.querySelector('nav a[href="#play"]').addEventListener('click', (e) => { if (G?.kind === 'drill') { e.preventDefault(); resume(); } });
  addEventListener('resize', () => draw());
  addEventListener('keydown', (e) => {
    if (!G || $('table').hidden || $('dialog').open || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toUpperCase(), onButton = document.activeElement?.closest('button:not(.card)');
    if (locked()) { if (k === 'ENTER' && !onButton) ($('next') ?? $('again'))?.click(); return; }
    const rank = k === 'T' ? 8 : RANKS.indexOf(k);
    if (rank >= 0 && k.length === 1) {
      const same = held().filter((x) => x.c < 52 && x.c >> 2 === rank), next = same.find((x) => !picked.has(x.id)), ids = new Set(picked);
      if (next) ids.add(next.id); else same.forEach((x) => ids.delete(x.id));
      pick(ids);
    } else if (k === 'ENTER' && !onButton) { e.preventDefault(); play(); }
    else if (k === 'P') pass();
    else if (k === 'H') hint();
    else if (k === 'Z') takeBack();
    else if (k === 'BACKSPACE') { e.preventDefault(); pick(new Set()); }
  });
}
function resume() {
  history.replaceState(null, '', '#play');
  const g = store.savedGame();
  if (g?.setup?.pos) return open({ ...g }).then(show, () => deal());
  return deal();
}

async function start() {
  document.documentElement.dataset.table = settings.table;
  bind();
  let got = 0;
  const bar = (n) => { got += n; $('loaded').style.width = `${Math.min(100, got / 44476)}%`; };
  try {
    const [wasm, engine, worker] = await Promise.all([get('engine.wasm', bar), fetch('engine.js').then((r) => r.text()), fetch('worker.js').then((r) => r.text()), netFile('v6', bar)]);
    const code = `${engine.replace('export async function', 'async function')}\n${worker}`;
    main = new Engine(code);
    lab = new Engine(code);
    await Promise.all([main, lab].map((e) => e.call('start', { wasm })));
    await main.net('v6');
  } catch (e) {
    $('load-note').textContent = `The game could not load (${e.message}). Check your connection and reload the page.`;
    return;
  }
  const page = location.hash.slice(1);
  await (['drills', 'progress', 'guide'].includes(page) ? openQuietly(page) : resume());
  store.connect(() => { if (!$('page').hidden) show(); });
}
async function openQuietly(page) { await resume(); go(page); }

start();
