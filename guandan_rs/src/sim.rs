//! Batched play: rollouts, look-ahead labels for training, search during play, and evaluation.

use crate::features::{self, Sparse};
use crate::hand::{Hand, Rng};
use crate::moves::{Counts, Move, TYPES};
use crate::net::{Batch, PolicyNet, ValueNet};

const WIDTH: usize = 512; // positions advanced together; larger batches fall out of cache

#[derive(Clone, Copy)]
pub struct Nets<'a> {
    pub policy: &'a PolicyNet,
    pub value: Option<&'a ValueNet>,
}

/// How far to look ahead from each candidate move.
#[derive(Clone, Copy)]
pub struct Lookahead {
    pub top_k: usize,
    pub depth: u32, // decisions played before asking the value network; u32::MAX = play to the end
    pub repeats: usize, // training: rollouts per action; play: sampled worlds
    pub tau: f32,   // softmax temperature inside rollouts, in units of the target
    pub prior: f32, // play: weight on the network's own score when picking a searched move
}

/// Legal moves and Q-values for a set of positions.
#[derive(Default)]
pub struct Scored {
    pub moves: Vec<Move>,
    ends: Vec<usize>,
    pub q: Vec<f32>,
    batch: Batch,
}

impl Scored {
    pub fn clear(&mut self) {
        self.moves.clear();
        self.ends.clear();
        self.batch.clear();
    }
    pub fn push(&mut self, g: &Hand, legal: &[Move]) {
        let b = &mut self.batch;
        features::state(g, &mut b.states);
        let mut counts = [0; 16];
        features::action_base(g, &mut counts, &mut b.bases);
        for m in legal {
            features::action_delta(g, &counts, m, &mut b.deltas);
        }
        b.sizes.push(legal.len());
        self.moves.extend_from_slice(legal);
        self.ends.push(self.moves.len());
    }
    pub fn run(&mut self, net: &PolicyNet) {
        self.q = if self.ends.is_empty() { vec![] } else { net.forward(&self.batch) };
    }
    pub fn range(&self, i: usize) -> std::ops::Range<usize> {
        if i == 0 { 0..self.ends[0] } else { self.ends[i - 1]..self.ends[i] }
    }
}

fn argmax(q: &[f32]) -> usize {
    (0..q.len()).max_by(|&a, &b| q[a].total_cmp(&q[b])).unwrap()
}

pub fn choose(q: &[f32], tau: f32, eps: f32, rng: &mut Rng) -> usize {
    if eps > 0.0 && rng.unit() < eps {
        return rng.below(q.len());
    }
    let best = argmax(q);
    if tau <= 0.0 {
        return best;
    }
    let weight = |v: f32| ((v - q[best]) / tau).exp();
    let mut u = rng.unit() * q.iter().map(|&v| weight(v)).sum::<f32>();
    for (i, &v) in q.iter().enumerate() {
        u -= weight(v);
        if u < 0.0 {
            return i;
        }
    }
    best
}

/// Play through forced moves; `legal` holds the options afterwards unless the hand ended.
pub fn settle(g: &mut Hand, legal: &mut Vec<Move>) {
    while !g.done {
        g.legal(legal);
        if legal.len() > 1 {
            return;
        }
        g.step(&legal[0]);
    }
}

/// Finish (or cut off at `depth`) every position; returns team 0's value, scaled to +-1.
pub fn rollout(nets: Nets, hands: &mut [Hand], depth: u32, tau: f32, rng: &mut Rng) -> Vec<f32> {
    let mut out = vec![0.0; hands.len()];
    let (mut scored, mut legal, mut full) = (Scored::default(), Vec::new(), Sparse::default());
    for (hands, out) in hands.chunks_mut(WIDTH).zip(out.chunks_mut(WIDTH)) {
        let mut active: Vec<usize> = (0..hands.len()).collect();
        let mut ply = 0;
        while !active.is_empty() {
            scored.clear();
            active.retain(|&i| {
                settle(&mut hands[i], &mut legal);
                if hands[i].done {
                    out[i] = hands[i].margin() as f32 / 3.0;
                } else if nets.value.is_none() || ply < depth {
                    scored.push(&hands[i], &legal);
                    return true;
                }
                !hands[i].done
            });
            if ply >= depth && nets.value.is_some() {
                full.clear();
                active.iter().for_each(|&i| features::full_state(&hands[i], &mut full));
                if !active.is_empty() {
                    for (&i, v) in active.iter().zip(nets.value.unwrap().forward(&full)) {
                        out[i] = if hands[i].current & 1 == 0 { v } else { -v };
                    }
                }
                break;
            }
            scored.run(nets.policy);
            for (n, &i) in active.iter().enumerate() {
                let r = scored.range(n);
                let pick = r.start + choose(&scored.q[r.clone()], tau, 0.0, rng);
                hands[i].step(&scored.moves[pick]);
            }
            ply += 1;
        }
    }
    out
}

/// Indices of the best `k` actions, then `extra` random others.
fn candidates(q: &[f32], k: usize, extra: usize, rng: &mut Rng) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..q.len()).collect();
    idx.sort_by(|&a, &b| q[b].total_cmp(&q[a]));
    let k = k.min(idx.len());
    rng.shuffle(&mut idx[k..]);
    idx.truncate(k + extra);
    idx
}

#[derive(Default)]
pub struct Samples {
    pub states: Vec<u8>,
    pub actions: Vec<u8>,
    pub index: Vec<i64>,
    pub targets: Vec<f32>,
    pub q: Vec<f32>, // the network's own estimate when the sample was made
    pub full: Vec<u8>,
    pub outcomes: Vec<f32>,
    pub decisions: usize,
    pub margins: Vec<i32>,
}

#[derive(Clone, Copy)]
pub struct SelfPlay {
    pub look: Lookahead,
    pub extra: usize,      // random candidates besides the top k
    pub label_prob: f32,   // share of decisions given look-ahead labels
    pub value_prob: f32,   // share of decisions used to train the value network
    pub tau: f32,
    pub eps: f32,
    pub tribute: f32,
}

/// Play `games` hands. At sampled decisions, each candidate action is tried in the real deal and
/// scored by look-ahead. Regressing on these averages over hidden cards with exactly the right
/// weights, so the learned Q never relies on information a player does not have.
pub fn self_play(nets: Nets, games: usize, o: SelfPlay, rng: &mut Rng) -> Samples {
    let mut s = Samples::default();
    let mut scored = Scored::default();
    let mut legal = Vec::new();
    let (mut branches, mut meta) = (Vec::new(), Vec::new());
    let mut hands: Vec<Hand> = (0..games).map(|_| { let t = rng.unit() < o.tribute; Hand::deal(rng, t) }).collect();
    let mut value_rows: Vec<(usize, bool)> = Vec::new();
    let mut full = Sparse::default();
    let mut active: Vec<usize> = (0..games).collect();
    loop {
        scored.clear();
        active.retain(|&i| {
            settle(&mut hands[i], &mut legal);
            if !hands[i].done {
                scored.push(&hands[i], &legal);
            }
            !hands[i].done
        });
        if active.is_empty() {
            break;
        }
        scored.run(nets.policy);
        s.decisions += active.len();
        for (n, &i) in active.iter().enumerate() {
            let (r, g) = (scored.range(n), &mut hands[i]);
            let q = &scored.q[r.clone()];
            if rng.unit() < o.value_prob {
                full.clear();
                features::full_state(g, &mut full);
                features::dense(full.row(0), features::FULL_DIM, &mut s.full);
                value_rows.push((i, g.current & 1 == 0));
            }
            if rng.unit() < o.label_prob {
                let row = s.states.len() / features::STATE_DIM;
                features::dense(scored.batch.states.row(n), features::STATE_DIM, &mut s.states);
                for a in candidates(q, o.look.top_k, o.extra, rng) {
                    let m = &scored.moves[r.start + a];
                    features::action_dense(g, m, &mut s.actions);
                    s.index.push(row as i64);
                    s.q.push(q[a]);
                    meta.push(g.current & 1 == 0);
                    if o.look.repeats == 0 {
                        continue; // only the network's own estimates are wanted
                    }
                    let mut next = g.clone();
                    next.step(m);
                    for _ in 1..o.look.repeats {
                        branches.push(next.clone());
                    }
                    branches.push(next);
                }
            }
            let pick = r.start + choose(q, o.tau, o.eps, rng);
            g.step(&scored.moves[pick]);
        }
    }
    let values = rollout(nets, &mut branches, o.look.depth, o.look.tau, rng);
    // With repeats = 0 there are no branches, hence no targets.
    s.targets = values
        .chunks(o.look.repeats.max(1))
        .zip(&meta)
        .map(|(v, &first)| v.iter().sum::<f32>() / v.len() as f32 * if first { 1.0 } else { -1.0 })
        .collect();
    s.margins = hands.iter().map(|h| h.margin()).collect();
    s.outcomes =
        value_rows.iter().map(|&(i, first)| s.margins[i] as f32 / 3.0 * if first { 1.0 } else { -1.0 }).collect();
    s
}

/// One side in an evaluation. With `search`, moves are chosen by look-ahead over sampled deals.
#[derive(Clone, Copy)]
pub struct Player<'a> {
    pub nets: Nets<'a>,
    pub search: Option<Lookahead>,
    pub tau: f32, // temperature when not searching; 0 plays the best move
}

/// Choose moves for positions owned by one player.
fn decide(player: &Player, hands: &[&Hand], scored: &Scored, rng: &mut Rng) -> Vec<usize> {
    let mut picks: Vec<usize> = (0..hands.len()).map(|n| choose(&scored.q[scored.range(n)], player.tau, 0.0, rng)).collect();
    let Some(look) = player.search else { return picks };
    let (mut branches, mut plan) = (Vec::new(), Vec::new());
    for (n, g) in hands.iter().enumerate() {
        let r = scored.range(n);
        let cand = candidates(&scored.q[r.clone()], look.top_k, 0, rng);
        for _ in 0..look.repeats {
            let mut world = (*g).clone();
            world.resample_hidden(g.current as usize, rng);
            for &a in &cand {
                let mut next = world.clone();
                next.step(&scored.moves[r.start + a]);
                branches.push(next);
            }
        }
        plan.push(cand);
    }
    let values = rollout(player.nets, &mut branches, look.depth, look.tau, rng);
    let mut at = 0;
    for (n, cand) in plan.iter().enumerate() {
        let sign = if hands[n].current & 1 == 0 { 1.0 } else { -1.0 };
        let own = &scored.q[scored.range(n)];
        // The simulations are noisy, so they only overrule the network when they disagree clearly.
        let weight = look.prior * look.repeats as f32;
        let mut total: Vec<f32> = cand.iter().map(|&a| weight * own[a]).collect();
        for w in values[at..at + cand.len() * look.repeats].chunks(cand.len()) {
            total.iter_mut().zip(w).for_each(|(t, v)| *t += v * sign);
        }
        at += cand.len() * look.repeats;
        picks[n] = cand[argmax(&total)];
    }
    picks
}

/// Play the given hands with `players[0]` as team 0; returns team 0's margins.
pub fn play(players: [Player; 2], hands: &mut [Hand], rng: &mut Rng) -> Vec<i32> {
    let mut legal = Vec::new();
    let mut scored = [Scored::default(), Scored::default()];
    let mut active: Vec<usize> = (0..hands.len()).collect();
    while !active.is_empty() {
        scored.iter_mut().for_each(|s| s.clear());
        let mut owned: [Vec<usize>; 2] = Default::default();
        active.retain(|&i| {
            settle(&mut hands[i], &mut legal);
            if !hands[i].done {
                let t = (hands[i].current & 1) as usize;
                scored[t].push(&hands[i], &legal);
                owned[t].push(i);
            }
            !hands[i].done
        });
        for t in 0..2 {
            scored[t].run(players[t].nets.policy);
            let view: Vec<&Hand> = owned[t].iter().map(|&i| &hands[i]).collect();
            let picks = decide(&players[t], &view, &scored[t], rng);
            for (n, (&i, pick)) in owned[t].iter().zip(picks).enumerate() {
                hands[i].step(&scored[t].moves[scored[t].range(n).start + pick]);
            }
        }
    }
    hands.iter().map(|h| h.margin()).collect()
}

pub fn counts_from(x: &[u8]) -> [Counts; 4] {
    std::array::from_fn(|p| std::array::from_fn(|c| x[p * TYPES + c]))
}
