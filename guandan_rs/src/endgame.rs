//! Equilibria of small endgames, with exact certificates.
//!
//! The remaining cards and hand sizes are public. Every deal of them starts out equally likely; `reweigh` can then
//! account for what the play so far says about each hand. Counterfactual
//! regret minimisation (CFR+) finds a strategy for each player. It carries no guarantee with four players, so the
//! result is checked instead: best responses are computed exactly over all deals.
//! - `gains[p]`: what player p could gain by changing only their own strategy. All zero = Nash equilibrium.
//! - `floor` / `ceiling`: team 0's value when the opposing (or own) team plays the best possible reply while
//!   seeing each other's cards. No real team can do better, so the value of the game lies between the two.

use crate::hand::{Hand, Rng};
use crate::moves::*;
use crate::sim::{choose, Nets, Scored};
use std::collections::HashMap;

/// Larger hands never give a tree small enough to solve.
pub const MAX_HAND: usize = 8;
const CLASSES: usize = 17; // sixteen strengths plus the wild

type Ranks = [u8; CLASSES];

fn class(card: usize, level: u8) -> usize {
    if card == wild_card(level) as usize { 16 } else { strength(card as u8, level) as usize }
}

struct Node {
    set: u32,   // information set of the player to act; unused at the end of a hand
    team: u32,  // the same if partners could see each other's cards
    child: u32, // first child in the next layer
    n: u8,      // number of moves, 0 at the end of a hand
    player: u8,
    value: f64, // team 0's levels, for finished hands
}

/// One player's view: what they hold and may play. `offset` locates its numbers in strategy vectors.
pub struct View {
    pub hand: Hand, // one deal consistent with it; use only what the player can see
    pub moves: Vec<Move>,
    pub offset: usize,
}

pub struct Endgame {
    layers: Vec<Vec<Node>>,
    chance: Vec<f64>, // probability of each root node (one per deal)
    dealt: Vec<[Ranks; 4]>,
    pub views: Vec<View>,
    team_offset: Vec<usize>,
    size: usize,
    team_size: usize,
}

type Shares<const N: usize> = Vec<([[u8; N]; 4], f64)>;

/// Every way to share `pool` among hands of sizes `left`, with the number of ways to do it with numbered cards.
fn share<const N: usize>(pool: &[u8; N], left: [u8; 4], limit: usize) -> Option<Shares<N>> {
    fn ways(n: u8, parts: [u8; 4]) -> f64 {
        let f = |k: u8| (1..=k as u64).product::<u64>() as f64;
        f(n) / parts.iter().map(|&k| f(k)).product::<f64>()
    }
    fn go<const N: usize>(
        c: usize, pool: &[u8; N], left: [u8; 4], hands: &mut [[u8; N]; 4], w: f64, out: &mut Shares<N>, limit: usize,
    ) {
        let Some(c) = (c..N).find(|&c| pool[c] > 0) else {
            out.push((*hands, w));
            return;
        };
        if out.len() > limit {
            return;
        }
        let n = pool[c];
        for a in 0..=n.min(left[0]) {
            for b in 0..=(n - a).min(left[1]) {
                for d in 0..=(n - a - b).min(left[2]) {
                    let e = n - a - b - d;
                    if e > left[3] {
                        continue;
                    }
                    let parts = [a, b, d, e];
                    (0..4).for_each(|p| hands[p][c] = parts[p]);
                    go(c + 1, pool, std::array::from_fn(|p| left[p] - parts[p]), hands, w * ways(n, parts), out, limit);
                }
            }
        }
        (0..4).for_each(|p| hands[p][c] = 0);
    }
    let mut out = vec![];
    go(0, pool, left, &mut [[0; N]; 4], 1.0, &mut out, limit);
    (out.len() <= limit).then_some(out)
}

fn ranks(hands: &[Counts; 4], level: u8) -> [Ranks; 4] {
    std::array::from_fn(|p| {
        let mut out = [0; CLASSES];
        (0..TYPES).for_each(|c| out[class(c, level)] += hands[p][c]);
        out
    })
}

/// Whether any player could hold a straight flush. Otherwise suits do not matter, and ranks are enough.
fn flush_possible(g: &Hand) -> bool {
    let has = |c: usize| g.hands.iter().any(|h| h[c] > 0) && c != wild_card(g.level) as usize;
    let wilds: u8 = g.hands.iter().map(|h| h[wild_card(g.level) as usize]).sum();
    g.left.iter().any(|&n| n >= 5)
        && (0..4).any(|suit| (0..10).any(|low| {
            let held = (0..5).filter(|&i| has((low + i + 12) % 13 * 4 + suit)).count() as u8;
            held + wilds >= 5
        }))
}

/// Endgames this solver handles, before knowing how large the tree is.
fn fits(g: &Hand) -> bool {
    g.left.iter().all(|&n| n as usize <= MAX_HAND) && !flush_possible(g)
}

#[derive(Default)]
struct Ids<K>(HashMap<K, u32>);

impl<K: std::hash::Hash + Eq> Ids<K> {
    fn get(&mut self, key: K) -> (u32, bool) {
        let next = self.0.len() as u32;
        let id = *self.0.entry(key).or_insert(next);
        (id, id == next)
    }
}

fn extend(history: u128, m: &Move, level: u8) -> u128 {
    // Everybody sees the ranks played, so they are the history (suits do not matter in these endgames).
    let mut seen = [0u8; CLASSES];
    m.cards().iter().for_each(|&c| seen[class(c as usize, level)] += 1);
    let mut h = history ^ (m.kind as u128 + 1) << 8 ^ m.key as u128;
    for c in seen {
        h = (h ^ c as u128).wrapping_mul(0x2D99787926D46932A4C1F32680F70C55).rotate_left(47);
    }
    h
}

impl Endgame {
    /// Build the full game tree from `root`, using only its public information. None if it is too large.
    pub fn new(root: &Hand, max_nodes: usize) -> Option<Self> {
        if root.done || !fits(root) {
            return None;
        }
        let level = root.level;
        let mut cards: Vec<Vec<u8>> = vec![vec![]; CLASSES];
        for c in 0..TYPES {
            for _ in 0..root.hands.iter().map(|h| h[c]).sum::<u8>() {
                cards[class(c, level)].push(c as u8);
            }
        }
        let deals = share::<CLASSES>(&std::array::from_fn(|c| cards[c].len() as u8), root.left, max_nodes)?;
        let total: f64 = deals.iter().map(|d| d.1).sum();
        let mut game = Endgame { layers: vec![], chance: vec![], dealt: vec![], views: vec![], team_offset: vec![], size: 0, team_size: 0 };
        let (mut sets, mut teams) = (Ids(HashMap::new()), Ids(HashMap::new()));
        let mut open: Vec<(Hand, u32, u128)> = vec![];
        for (n, (ranks, w)) in deals.iter().enumerate() {
            let mut g = root.clone();
            g.hands = [[0; TYPES]; 4];
            g.known = [[0; TYPES]; 4];
            for c in 0..CLASSES {
                let mut next = cards[c].iter();
                for p in 0..4 {
                    next.by_ref().take(ranks[p][c] as usize).for_each(|&x| g.hands[p][x as usize] += 1);
                }
            }
            game.dealt.push(*ranks);
            open.push((g, n as u32, 0));
            game.chance.push(w / total);
        }
        let (mut legal, mut nodes) = (vec![], 0);
        while !open.is_empty() {
            let (mut layer, mut next) = (Vec::with_capacity(open.len()), vec![]);
            for (mut g, deal, mut history) in open {
                while !g.done {
                    g.legal(&mut legal);
                    if legal.len() > 1 {
                        break;
                    }
                    history = extend(history, &legal[0], level);
                    g.step(&legal[0]);
                }
                if g.done {
                    layer.push(Node { set: 0, team: 0, child: 0, n: 0, player: 0, value: g.margin() as f64 });
                    continue;
                }
                let p = g.current as usize;
                let start = &deals[deal as usize].0;
                let (set, new) = sets.get((p as u8, start[p], history));
                if new {
                    game.views.push(View { hand: g.clone(), moves: legal.clone(), offset: game.size });
                    game.size += legal.len();
                }
                let (team, new) = teams.get((p as u8, start[p], start[(p + 2) % 4], history));
                if new {
                    game.team_offset.push(game.team_size);
                    game.team_size += legal.len();
                }
                let (child, n) = (next.len() as u32, legal.len() as u8);
                layer.push(Node { set, team, child, n, player: p as u8, value: 0.0 });
                for m in &legal {
                    let mut h = g.clone();
                    h.step(m);
                    next.push((h, deal, extend(history, m, level)));
                }
            }
            nodes += layer.len();
            if nodes + next.len() > max_nodes || game.size > max_nodes / 2 {
                return None;
            }
            game.layers.push(layer);
            open = next;
        }
        Some(game)
    }

    /// Weight each deal by how likely it makes the first `now` moves of `record`, all chosen by `nets`.
    /// None if there are too many ways to deal the actual cards (suits mattered earlier in the hand).
    pub fn reweigh(&mut self, nets: Nets, record: &Record, now: usize) -> Option<()> {
        let g = &record[now].0;
        let pool: Counts = std::array::from_fn(|c| g.hands.iter().map(|h| h[c]).sum());
        let deals = share(&pool, g.left, 100_000)?;
        let logs = likelihood(nets, record, now, &deals);
        let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let at: HashMap<[Ranks; 4], usize> = self.dealt.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        self.chance.fill(0.0);
        for ((hands, ways), log) in deals.iter().zip(logs) {
            self.chance[at[&ranks(hands, g.level)]] += ways * (log - top).exp();
        }
        let total: f64 = self.chance.iter().sum();
        self.chance.iter_mut().for_each(|w| *w /= total);
        Some(())
    }

    /// (probability given to the real deal, what a calibrated belief would give it on average).
    pub fn calibration(&self, real: &Hand) -> (f64, f64) {
        let actual = ranks(&real.hands, real.level);
        let at = self.dealt.iter().position(|d| *d == actual);
        (at.map_or(0.0, |i| self.chance[i]), self.chance.iter().map(|w| w * w).sum())
    }

    pub fn deals(&self) -> usize {
        self.chance.len()
    }
    pub fn nodes(&self) -> usize {
        self.layers.iter().map(|l| l.len()).sum()
    }
    fn offset(&self, node: &Node) -> usize {
        self.views[node.set as usize].offset
    }
    /// Views at the first decision, one per hand the player to act might hold, with their probability.
    pub fn roots(&self) -> Vec<(u32, f64)> {
        let mut out: Vec<(u32, f64)> = vec![];
        let mut at = HashMap::new();
        for (node, w) in self.layers[0].iter().zip(&self.chance).filter(|(node, _)| node.n > 0) {
            let i = *at.entry(node.set).or_insert_with(|| { out.push((node.set, 0.0)); out.len() - 1 });
            out[i].1 += w;
        }
        out
    }

    /// Chance of reaching each node through chance and through each player's own choices.
    fn reach(&self, strategy: &[f64]) -> Vec<Vec<[f64; 5]>> {
        let mut out: Vec<Vec<[f64; 5]>> = vec![self.chance.iter().map(|&w| [1.0, 1.0, 1.0, 1.0, w]).collect()];
        for (d, layer) in self.layers.iter().enumerate().take(self.layers.len() - 1) {
            let mut next = vec![[0.0; 5]; self.layers[d + 1].len()];
            for (node, r) in layer.iter().zip(&out[d]) {
                let at = if node.n > 0 { self.offset(node) } else { 0 };
                for a in 0..node.n as usize {
                    let mut x = *r;
                    x[node.player as usize] *= strategy[at + a];
                    next[node.child as usize + a] = x;
                }
            }
            out.push(next);
        }
        out
    }

    /// Team 0's value of every node. Players in `best` (a bit mask) reply optimally to the others; if there are
    /// two of them, they see each other's cards.
    fn values(&self, strategy: &[f64], reach: &[Vec<[f64; 5]>], best: u8) -> Vec<Vec<f64>> {
        let shared = best.count_ones() > 1;
        let mut out = vec![vec![]; self.layers.len()];
        let mut scores = vec![0.0; if shared { self.team_size } else if best > 0 { self.size } else { 0 }];
        for d in (0..self.layers.len()).rev() {
            let below = if d + 1 < out.len() { std::mem::take(&mut out[d + 1]) } else { vec![] };
            let at = |node: &Node| if shared { self.team_offset[node.team as usize] } else { self.offset(node) };
            let replies = |node: &Node| node.n > 0 && best >> node.player & 1 == 1;
            for (node, r) in self.layers[d].iter().zip(&reach[d]).filter(|(node, _)| replies(node)) {
                // Weight by how likely chance and the players who are not replying are to get here.
                let w: f64 = r[4] * (0..4).filter(|p| best >> p & 1 == 0).map(|p| r[p]).product::<f64>();
                let sign = if node.player & 1 == 0 { w } else { -w };
                for a in 0..node.n as usize {
                    scores[at(node) + a] += sign * below[node.child as usize + a];
                }
            }
            let here = self.layers[d].iter().map(|node| {
                let children = &below[node.child as usize..][..node.n as usize];
                if node.n == 0 {
                    node.value
                } else if replies(node) {
                    let s = &scores[at(node)..][..node.n as usize];
                    children[(0..s.len()).fold(0, |b, a| if s[a] > s[b] { a } else { b })]
                } else {
                    children.iter().zip(&strategy[self.offset(node)..]).map(|(v, p)| v * p).sum()
                }
            }).collect();
            if d + 1 < out.len() {
                out[d + 1] = below;
            }
            out[d] = here;
        }
        out
    }

    fn total(&self, values: &[Vec<f64>]) -> f64 {
        values[0].iter().zip(&self.chance).map(|(v, w)| v * w).sum()
    }

    pub fn check(&self, strategy: &[f64]) -> Certificate {
        let reach = self.reach(strategy);
        let value = |best| self.total(&self.values(strategy, &reach, best));
        let base = value(0);
        Certificate {
            value: base,
            gains: std::array::from_fn(|p| (value(1 << p) - base) * if p & 1 == 0 { 1.0 } else { -1.0 }),
            floor: value(0b1010),
            ceiling: value(0b0101),
        }
    }

    /// Value of each move in each view for the team to act, when everyone follows `strategy`. Views never reached get 0.
    pub fn move_values(&self, strategy: &[f64]) -> Vec<f64> {
        let reach = self.reach(strategy);
        let values = self.values(strategy, &reach, 0);
        let (mut out, mut weight) = (vec![0.0; self.size], vec![0.0; self.views.len()]);
        for (d, layer) in self.layers.iter().enumerate() {
            for (node, r) in layer.iter().zip(&reach[d]).filter(|(node, _)| node.n > 0) {
                let w: f64 = r[4] * (0..4).filter(|&p| p != node.player as usize).map(|p| r[p]).product::<f64>();
                let sign = if node.player & 1 == 0 { w } else { -w };
                weight[node.set as usize] += w;
                for a in 0..node.n as usize {
                    out[self.offset(node) + a] += sign * values[d + 1][node.child as usize + a];
                }
            }
        }
        for (v, w) in self.views.iter().zip(weight) {
            out[v.offset..][..v.moves.len()].iter_mut().for_each(|x| *x /= f64::max(w, 1e-300));
        }
        out
    }

    /// CFR+ until nobody can gain more than `target` levels, or `rounds` run out.
    pub fn solve(&self, rounds: usize, target: f64) -> (Vec<f64>, Certificate, usize) {
        let (mut regret, mut sum) = (vec![0.0f64; self.size], vec![0.0f64; self.size]);
        let mut now = self.normalised(&regret);
        let mut round = 0;
        loop {
            round += 1;
            for player in 0..4u8 {
                let reach = self.reach(&now);
                let values = self.values(&now, &reach, 0);
                let mut touched = false;
                for (d, layer) in self.layers.iter().enumerate() {
                    for (n, node) in layer.iter().enumerate().filter(|(_, node)| node.n > 0 && node.player == player) {
                        touched = true;
                        let (r, at) = (&reach[d][n], self.offset(node));
                        let others: f64 = r[4] * (0..4).filter(|&p| p != player as usize).map(|p| r[p]).product::<f64>();
                        let sign = if player & 1 == 0 { others } else { -others };
                        for a in 0..node.n as usize {
                            regret[at + a] += sign * (values[d + 1][node.child as usize + a] - values[d][n]);
                            sum[at + a] += round as f64 * r[4] * r[player as usize] * now[at + a];
                        }
                    }
                }
                if touched {
                    regret.iter_mut().for_each(|x| *x = x.max(0.0));
                    now = self.normalised(&regret);
                }
            }
            if round % 25 == 0 || round >= rounds {
                let mean = self.normalised(&sum);
                let proof = self.check(&mean);
                if round >= rounds || proof.gains.iter().all(|&g| g <= target) {
                    return (mean, proof, round);
                }
            }
        }
    }

    /// Scale each view's numbers to add up to one; uniform where they are all zero.
    fn normalised(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.size];
        for v in &self.views {
            let range = v.offset..v.offset + v.moves.len();
            let total: f64 = x[range.clone()].iter().sum();
            for i in range {
                out[i] = if total > 1e-300 { x[i] / total } else { 1.0 / v.moves.len() as f64 };
            }
        }
        out
    }

    /// The same strategy without any mixing: always its most frequent move.
    pub fn purified(&self, strategy: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.size];
        for v in &self.views {
            let p = &strategy[v.offset..][..v.moves.len()];
            out[v.offset + (0..p.len()).fold(0, |b, a| if p[a] > p[b] { a } else { b })] = 1.0;
        }
        out
    }

    /// The network's play as a strategy: its favourite move, or its probabilities if `tau` > 0.
    pub fn network(&self, nets: Nets, tau: f32) -> Vec<f64> {
        let mut out = vec![0.0; self.size];
        for views in self.views.chunks(512) {
            let mut scored = Scored::new(nets.policy);
            views.iter().for_each(|v| scored.push(&v.hand, &v.moves));
            scored.run(nets.policy);
            for (n, v) in views.iter().enumerate() {
                let q = &scored.q[scored.range(n)];
                let top = (0..q.len()).max_by(|&a, &b| q[a].total_cmp(&q[b])).unwrap();
                if tau <= 0.0 {
                    out[v.offset + top] = 1.0;
                    continue;
                }
                let p: Vec<f64> = q.iter().map(|x| (((x - q[top]) / tau) as f64).exp()).collect();
                let total: f64 = p.iter().sum();
                p.iter().enumerate().for_each(|(a, x)| out[v.offset + a] = x / total);
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Certificate {
    pub value: f64,
    pub gains: [f64; 4],
    pub floor: f64,
    pub ceiling: f64,
}

impl Certificate {
    pub fn row(&self) -> [f64; 7] {
        let g = self.gains;
        [self.value, g[0], g[1], g[2], g[3], self.floor, self.ceiling]
    }
}

/// Randomness of the policy that plays up to the endgame.
const PLAY_TAU: f32 = 0.5;

/// One self-play hand: every position with the move chosen there.
pub type Record = Vec<(Hand, Move)>;

/// Self-play hands without tribute, so that all public information is in the plays.
pub fn collect(nets: Nets, games: usize, rng: &mut Rng) -> Vec<Record> {
    let mut hands: Vec<Hand> = (0..games).map(|_| Hand::deal(rng, false)).collect();
    let mut records: Vec<Record> = vec![vec![]; games];
    let (mut legal, mut scored) = (vec![], Scored::new(nets.policy));
    let mut active: Vec<usize> = (0..games).collect();
    while !active.is_empty() {
        scored.clear();
        active.retain(|&i| {
            let g = &mut hands[i];
            while !g.done {
                g.legal(&mut legal);
                if legal.len() > 1 {
                    scored.push(g, &legal);
                    return true;
                }
                records[i].push((g.clone(), legal[0]));
                g.step(&legal[0]);
            }
            false
        });
        scored.run(nets.policy);
        for (n, &i) in active.iter().enumerate() {
            let r = scored.range(n);
            let m = scored.moves[r.start + choose(&scored.q[r.clone()], PLAY_TAU, 0.0, rng)];
            records[i].push((hands[i].clone(), m));
            hands[i].step(&m);
        }
    }
    records
}

/// Positions of a record this solver may handle, in order.
pub fn spots(record: &Record, max_total: u8) -> impl Iterator<Item = usize> + '_ {
    let small = move |g: &Hand| g.left.iter().sum::<u8>() <= max_total && fits(g);
    let mut legal = vec![];
    (0..record.len()).filter(move |&t| {
        small(&record[t].0) && {
            record[t].0.legal(&mut legal);
            legal.len() > 1
        }
    })
}

/// Log-probability that the policy makes the first `now` moves of `record`, for each deal of the cards left then.
/// A move depends only on public information and the mover's own cards, so players can be handled one by one.
fn likelihood(nets: Nets, record: &Record, now: usize, deals: &Shares<TYPES>) -> Vec<f64> {
    let mut out = vec![0.0; deals.len()];
    let mut legal = vec![];
    for p in 0..4 {
        let mut at: HashMap<Counts, usize> = HashMap::new();
        let which: Vec<usize> = deals.iter().map(|(d, _)| { let n = at.len(); *at.entry(d[p]).or_insert(n) }).collect();
        let mut logs = vec![0.0; at.len()];
        for (g, m) in record[..now].iter().filter(|(g, _)| g.current as usize == p) {
            let mut scored = Scored::new(nets.policy);
            let mut asked = vec![];
            for (held, &id) in &at {
                // Cards played since then are known; only the ones still held change.
                let mut h = g.clone();
                (0..TYPES).for_each(|c| h.hands[p][c] = h.hands[p][c] + held[c] - record[now].0.hands[p][c]);
                h.legal(&mut legal);
                let same = |x: &Move| (x.kind, x.key) == (m.kind, m.key) && x.cards() == m.cards();
                match legal.iter().position(same) {
                    None => logs[id] = f64::NEG_INFINITY,
                    Some(_) if legal.len() == 1 => {}
                    Some(i) => {
                        scored.push(&h, &legal);
                        asked.push((id, i));
                    }
                }
            }
            scored.run(nets.policy);
            for (n, (id, i)) in asked.into_iter().enumerate() {
                let q = &scored.q[scored.range(n)];
                let total: f64 = q.iter().map(|x| (((x - q[i]) / PLAY_TAU) as f64).exp()).sum();
                logs[id] -= total.ln();
            }
        }
        out.iter_mut().zip(which).for_each(|(x, i)| *x += logs[i]);
    }
    out
}
