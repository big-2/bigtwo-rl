// Cards, names of plays, match scoring and the coach's explanations. No DOM here.
export const RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'];
export const SUITS = ['D', 'C', 'H', 'S'];
export const SUIT_NAMES = { D: 'diamonds', C: 'clubs', H: 'hearts', S: 'spades' };
export const [PASS, SINGLE, PAIR, TRIPLE, FULL, STRAIGHT, TUBE, PLATE, BOMB, FLUSH, JOKERS] = Array(11).keys();
export const SEATS = ['You', 'Tiger', 'Ox', 'Snake'];

export const isJoker = (c) => c >= 52;
export const wildOf = (level) => level * 4 + 2;
export const strength = (c, level) => (c >= 52 ? c - 38 : c >> 2 === level ? 13 : c >> 2);
export const cardName = (c) =>
  c === 53 ? 'big joker' : c === 52 ? 'small joker' : `${RANKS[c >> 2]} of ${SUIT_NAMES[SUITS[c & 3]]}`;
const keyRank = (key, level) => (key === 15 ? 'big joker' : key === 14 ? 'small joker' : RANKS[key === 13 ? level : key]);

/** "pair of 8s", "straight to 9", ... */
export function moveName(m, level) {
  const r = keyRank(m.key, level), many = m.key >= 14 ? `${r}s` : `${r}s`, top = RANKS[m.key];
  switch (m.kind) {
    case PASS: return 'pass';
    case SINGLE: return m.key >= 14 ? r : `single ${r}`;
    case PAIR: return `pair of ${many}`;
    case TRIPLE: return `three ${many}`;
    case FULL: return `full house, ${many}`;
    case STRAIGHT: return `straight to ${top}`;
    case TUBE: return `three pairs to ${top}`;
    case PLATE: return `two triples to ${top}`;
    case BOMB: return `${m.cards.length}-card bomb, ${many}`;
    case FLUSH: return `straight flush to ${top}`;
    default: return 'four-joker bomb';
  }
}
export const withArticle = (name) => (/^(three|two|\d|big|small)/.test(name) ? name : `a ${name}`);
export const playText = (m, level) => (m.kind === PASS ? 'pass' : `${withArticle(moveName(m, level))}`);

/** Apply a hand result to a match. Mirrors advance() in guandan_rl/core/match.py. */
export function advance({ levels, declarer, fails }, winner, gain) {
  levels = [...levels];
  fails = [...fails];
  if (levels[declarer] === 12) {
    if (winner === declarer && gain >= 2) return { levels, declarer, fails, winner };
    if (++fails[declarer] >= 3) levels[declarer] = fails[declarer] = 0;
    if (winner !== declarer) levels[winner] = Math.min(12, levels[winner] + gain);
  } else levels[winner] = Math.min(12, levels[winner] + gain);
  return { levels, declarer: winner, fails, winner: null };
}

/** Cards nobody has shown yet and you do not hold, by strength 0..15. */
export function unseen(pos) {
  const n = Array(54).fill(2);
  for (const c of pos.hands[0]) n[c]--;
  for (const p of pos.played) for (const c of p) n[c]--;
  const out = Array(16).fill(0);
  n.forEach((k, c) => (out[strength(c, pos.level)] += k));
  return out;
}

const foesOf = (pos) => [1, 3].filter((p) => pos.left[p] > 0);
export const shortFoe = (pos, n = 2) => foesOf(pos).filter((p) => pos.left[p] <= n).sort((a, b) => pos.left[a] - pos.left[b] || a - b)[0];

/** What kind of decision this is, for progress and drills. */
export function themeOf(pos, moves) {
  if (shortFoe(pos)) return 'danger';
  if (!pos.last) return 'lead';
  if (pos.lastPlayer === 2) return 'partner';
  return moves.some((m) => m.kind > PASS && m.kind < BOMB) ? 'beat' : 'bomb';
}
export const THEMES = {
  lead: 'Leading', beat: 'Beat or pass', bomb: 'Bomb or wait', danger: 'Someone is nearly out', partner: "Your partner's play",
};

/** Best or good: the network would often play it. Fine: sometimes. Doubtful: hardly ever, so check it with playouts. */
export function gradeOf(advice) {
  const p = advice.moves[advice.yours].p;
  return advice.yours === 0 ? 'best' : p >= 0.2 ? 'good' : p >= 0.04 ? 'fine' : 'doubt';
}

/** One plain reason to prefer `best` to `yours`, from the rules in docs/guandan_strategy.md. */
export function explain(pos, yours, best, now) {
  const { level } = pos, wild = wildOf(level), foe = shortFoe(pos);
  const plays = (m) => m.plays - m.bombs, extra = plays(yours) - plays(best);
  const cards = (n) => `${n} ${n === 1 ? 'card' : 'cards'}`;
  const danger = foe && `${SEATS[foe]} has ${cards(pos.left[foe])}`;
  const wilds = (m) => m.cards.filter((c) => c === wild).length;
  const count = (m) => { const n = plays(m); return n <= 0 ? 'no more plays than bombs' : `${n} ${n === 1 ? 'play' : 'plays'}`; };
  if (yours.kind === PASS) {
    if (pos.lastPlayer !== 2 && pos.left[pos.lastPlayer] <= 2)
      return `${SEATS[pos.lastPlayer]} has ${cards(pos.left[pos.lastPlayer])} left. If nobody beats this, they lead again and may go out.`;
    if (best.kind >= BOMB) return plays(best) <= 1 ? 'Bomb now: it leaves you almost done, with the lead.' : 'This is a spot worth a bomb: taking the lead matters more than saving it.';
    if (plays(best) < now.plays - now.bombs) return 'You need to make that play at some point anyway, and here it also fights for the lead.';
    return 'Beating it costs you little, and gives you a chance at the lead.';
  }
  if (!pos.last && foe && yours.cards.length === pos.left[foe] && best.cards.length !== yours.cards.length)
    return `${danger}. Leading ${yours.cards.length === 1 ? 'a single' : 'that size'} gives them a way out.`;
  if (best.kind === PASS) {
    if (pos.lastPlayer === 2) return 'Your partner is already winning this trick. Let it stand.';
    if (yours.kind >= BOMB) return 'Save the bomb. Nobody is close to going out, and it is worth more later.';
    if (plays(yours) >= now.plays - now.bombs) return 'Winning this breaks up your hand: you would need as many plays as before.';
    return 'Those cards are worth more later than this trick is now.';
  }
  if (yours.kind >= BOMB && best.kind < BOMB) return 'A normal play does the job. Keep the bomb.';
  if (extra > 0) return `Your play leaves you needing ${count(yours)} (after subtracting bombs). This one leaves ${count(best)}.`;
  if (wilds(yours) > wilds(best)) return 'Keep the wild card. It turns three of a kind into a bomb.';
  if (yours.kind === best.kind && yours.key > best.key) return pos.last ? 'A lower one also wins. Keep the high cards.' : 'Lead the low ones first. High cards win you the lead back.';
  if (yours.kind === best.kind && yours.key < best.key) return danger ? `${danger}. Go high so they cannot get over it.` : 'Go higher here, to make it harder to beat.';
  if (best.kind >= BOMB) return 'Take control with the bomb here.';
  if (extra < 0) return 'Your play empties your hand faster, but it gives the others an easier trick to win.';
  return pos.last ? 'It keeps better cards for later.' : 'Both keep your hand intact. This shape is harder for the others to answer, or keeps better cards for later.';
}
