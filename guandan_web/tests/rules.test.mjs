import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, explain, gradeOf, moveName, strength, unseen, withArticle } from '../site/rules.js';

const m = (levels, declarer, fails = [0, 0]) => ({ levels, declarer, fails });
test('match scoring', () => {
  assert.deepEqual(advance(m([0, 0], 0), 1, 3), { levels: [0, 3], declarer: 1, fails: [0, 0], winner: null });
  assert.equal(advance(m([11, 0], 0), 0, 3).levels[0], 12); // A cannot be skipped
  assert.equal(advance(m([12, 5], 0), 0, 2).winner, 0);
  assert.deepEqual(advance(m([12, 5], 0), 0, 1), { levels: [12, 5], declarer: 0, fails: [1, 0], winner: null });
  assert.deepEqual(advance(m([12, 5], 0, [2, 0]), 1, 2), { levels: [0, 7], declarer: 1, fails: [0, 0], winner: null });
  assert.equal(advance(m([12, 5], 1), 0, 3).winner, null); // must declare to win
});
test('names', () => {
  const name = (kind, key, n = 1) => withArticle(moveName({ kind, key, cards: Array(n).fill(0) }, 5));
  assert.equal(name(1, 13), 'a single 7');
  assert.equal(name(1, 15), 'big joker');
  assert.equal(name(5, 3), 'a straight to 5');
  assert.equal(name(8, 13, 5), '5-card bomb, 7s');
});
test('unseen cards and strength', () => {
  assert.equal(strength(5 * 4, 5), 13);
  const u = unseen({ level: 5, hands: [[20, 20, 53]], played: [[0], [], [], []] });
  assert.deepEqual([u[0], u[13], u[15], u[14]], [7, 6, 1, 2]);
  assert.equal(u.reduce((a, b) => a + b), 104);
});
test('grades and reasons', () => {
  assert.equal(gradeOf({ yours: 1, moves: [{ p: 0.6 }, { p: 0.3 }] }), 'good');
  assert.equal(gradeOf({ yours: 1, moves: [{ p: 0.99 }, { p: 0.01 }] }), 'doubt');
  const pos = { level: 0, left: [5, 1, 9, 9], last: null, lastPlayer: 0 };
  const mv = (kind, key, cards, plays, bombs = 0) => ({ kind, key, cards, plays, bombs });
  assert.match(explain(pos, mv(1, 3, [12], 2), mv(2, 5, [20, 21], 2), { plays: 3, bombs: 0 }), /way out/);
  const follow = { ...pos, last: {}, lastPlayer: 1 };
  assert.match(explain(follow, mv(0, 0, [], 3), mv(1, 9, [36], 2), { plays: 3, bombs: 0 }), /Tiger has 1 card left/);
});
