// The browser engine against the Python rules and network. Run: tests/run.sh
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { loadEngine } from '../site/engine.js';

const site = new URL('../site/', import.meta.url), read = (p) => readFileSync(new URL(p, site));
const engine = await loadEngine(read('engine.wasm'));
engine.addNet('v6', Buffer.from(JSON.parse(read('nets/v6.json')), 'base64'));
const { games, picks } = JSON.parse(readFileSync(process.env.CASES));
const full = (p) => ({ ...p, played: [[], [], [], []], left: [27, 27, 27, 27], last: null, lastPlayer: 0,
  recent: [null, null, null, null], passes: 0, order: [0, 0, 0, 0], finished: 0, done: false });
const cards = (m) => m.cards.toSorted((a, b) => a - b).join();

test('plays the same moves as Python', () => {
  let same = 0, all = 0;
  for (const g of games) {
    let pos = engine.call('set', { pos: full(g.pos) });
    for (const step of g.log) {
      assert.equal(pos.current, step.player);
      const { moves } = engine.call('advise', { net: 'v6' });
      assert.equal(moves.length, step.legal);
      all++;
      same += moves[0].kind === step.move.kind && cards(moves[0]) === cards(step.move);
      pos = engine.call('play', { move: step.move });
    }
    assert.ok(pos.done);
    assert.deepEqual(pos.order, g.order);
  }
  assert.ok(same / all > 0.995, `${same} of ${all}`); // half precision may flip a near tie
});

test('reads hand-picked cards like Python', () => {
  const kinds = new Set();
  for (const p of picks) {
    const g = games[p.game];
    engine.call('set', { pos: full(g.pos), log: g.log.slice(0, p.ply).map((s) => s.move) });
    const found = engine.call('read', { cards: p.cards }).map((m) => [m.kind, m.key, m.ok]);
    const order = (x) => x.toSorted((a, b) => a[0] - b[0] || a[1] - b[1]);
    assert.deepEqual(order(found), order(p.found), JSON.stringify(p));
    found.forEach((f) => kinds.add(f[0]));
  }
  assert.ok(kinds.size >= 4);
});

test('rejects illegal plays', () => {
  engine.call('set', { pos: full(games[0].pos) });
  const me = games[0].pos.hands[games[0].pos.current];
  const other = [...Array(54).keys()].find((c) => !me.includes(c));
  assert.throws(() => engine.call('play', { move: { kind: 0, key: 0, cards: [] } }), /lead/);
  assert.throws(() => engine.call('play', { move: { kind: 1, key: other >> 2, cards: [other] } }), /hold/);
  assert.throws(() => engine.call('play', { move: { kind: 2, key: 0, cards: [me[0], me[26]] } }), /combination/);
});

test('arranging uses every card and matches the plan', () => {
  for (const g of games) {
    engine.call('set', { pos: full(g.pos) });
    for (const seat of [0, 1, 2, 3]) {
      const a = engine.call('arrange', { seat }), used = a.groups.flatMap((m) => m.cards).sort((x, y) => x - y);
      assert.deepEqual(used, g.pos.hands[seat]);
      assert.equal(a.groups.filter((m) => m.kind < 8).length, a.plays);
      assert.equal(a.groups.filter((m) => m.kind >= 8).length, a.bombs);
    }
  }
});

test('tribute: the receiver picks the card to return', () => {
  let asked = 0;
  for (let seed = 1; seed < 30; seed++) {
    const args = { seed, level: 4, order: [0, 2, 1, 3] }, first = engine.call('deal', args);
    assert.ok(first.pos.hands.every((h) => h.length === 27));
    if (!first.tributes.length) continue;
    asked++;
    assert.equal(first.tributes.find((t) => t.receiver === 0).paid >= 0, true);
    const back = first.options.at(-1), second = engine.call('deal', { ...args, back });
    assert.equal(second.tributes.find((t) => t.receiver === 0).back, back);
    assert.ok(first.options.every((c) => c >> 2 <= 8));
  }
  assert.ok(asked > 10);
});

test('drills put the decision in seat 0', () => {
  for (const kind of ['lead', 'beat', 'bomb', 'danger', 'endgame', 'partner']) {
    let passes = 0;
    for (let seed = 1; seed <= 6; seed++) {
      const pos = engine.call('drill', { net: 'v6', kind, seed });
      assert.equal(pos.current, 0);
      assert.deepEqual(pos.hands.map((h) => h.length), pos.left);
      engine.call('set', { pos });
      const { moves } = engine.call('advise', { net: 'v6' });
      assert.ok(moves[0].p > 0.7);
      passes += moves[0].kind === 0;
    }
    if (kind === 'beat') assert.ok(passes > 0 && passes < 6, `${passes}`);
  }
});

test('playouts agree that moves the network never plays are worse', () => {
  let gap = 0;
  for (let seed = 1; seed <= 5; seed++) {
    engine.call('set', { pos: engine.call('drill', { net: 'v6', kind: 'lead', seed }) });
    const { moves } = engine.call('advise', { net: 'v6' });
    const rows = engine.call('check', { net: 'v6', seed: 1, worlds: 40, moves: [moves[0], moves.at(-1)] });
    assert.equal(rows.length, 40);
    assert.ok(rows.flat().every((x) => Number.isInteger(x) && x !== 0 && Math.abs(x) <= 3));
    gap += rows.reduce((sum, r) => sum + r[0] - r[1], 0) / 200;
  }
  assert.ok(gap > 0.3, `${gap}`);
});
