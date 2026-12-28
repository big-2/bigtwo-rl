//! Decision logs for strategy analysis: what was held, what was possible, how often the policy
//! plays it, and how the same deal ends after each option.

use crate::hand::{Hand, Rng};
use crate::moves::*;
use crate::sim::{choose, rollout, settle, Nets, Scored};

/// Fewest plays needed to empty a hand, as (plays without bombs, bombs), minimising plays - bombs.
/// A bomb usually wins the lead back, so it pays for one weak play. Full houses count as one play.
pub fn plan(hand: &Counts, level: u8) -> (u8, u8) {
    let mut natural = *hand;
    let wilds = std::mem::take(&mut natural[wild_card(level) as usize]) as usize;
    let mut best = plan_wild(&natural, wilds, level as usize);
    let mut flushes: Vec<Vec<u8>> = vec![];
    straight_flushes(&natural, wilds, |_, cards| flushes.push(cards.to_vec()));
    for cards in flushes {
        let mut rest = natural;
        cards.iter().for_each(|&c| rest[c as usize] -= 1);
        let (p, b) = plan_wild(&rest, wilds + cards.len() - 5, level as usize);
        best = better(best, (p, b + 1));
    }
    (best.0 as u8, best.1 as u8)
}

fn better(a: (i32, i32), b: (i32, i32)) -> (i32, i32) {
    if (b.0 - b.1, b.0) < (a.0 - a.1, a.0) { b } else { a }
}

fn plan_wild(natural: &Counts, wilds: usize, level: usize) -> (i32, i32) {
    let mut ranks: [u8; 13] = std::array::from_fn(|r| natural[r * 4..r * 4 + 4].iter().sum());
    let (small, big) = (natural[SMALL_JOKER], natural[BIG_JOKER]);
    let all = small == 2 && big == 2;
    // Joker pairs can ride along in a full house, single jokers cannot.
    let pairs = if all { 0 } else { (small == 2) as i32 + (big == 2) as i32 };
    let jokers = ((small == 1) as i32 + (big == 1) as i32, all as i32);
    let mut best = (99, 0);
    // Give each wild every possible rank in turn.
    let options = |n: usize| if n > 0 { 0..13 } else { level..level + 1 };
    for a in options(wilds) {
        for b in options(wilds.saturating_sub(1)) {
            if wilds == 2 && b < a {
                continue;
            }
            ranks[a] += (wilds > 0) as u8;
            ranks[b] += (wilds > 1) as u8;
            pack(&mut ranks, pairs, 0, 0, &mut best);
            ranks[a] -= (wilds > 0) as u8;
            ranks[b] -= (wilds > 1) as u8;
        }
    }
    (best.0 + jokers.0, best.1 + jokers.1)
}

/// Try every set of straights, tubes and plates; the rest goes as groups of one rank.
fn pack(ranks: &mut [u8; 13], pairs: i32, start: usize, taken: i32, best: &mut (i32, i32)) {
    let mut n = [0i32; 5];
    ranks.iter().for_each(|&c| n[c.min(4) as usize] += 1);
    *best = better(*best, (taken + n[1] + (n[2] + pairs).max(n[3]), n[4]));
    for i in start..35 {
        let (window, length, size) = if i < 10 { (i, 5, 1) } else if i < 22 { (i - 10, 3, 2) } else { (i - 22, 2, 3) };
        let rank = |j: usize| if window + j == 0 { 12 } else { window + j - 1 };
        if (0..length).all(|j| ranks[rank(j)] >= size) {
            (0..length).for_each(|j| ranks[rank(j)] -= size);
            pack(ranks, pairs, i, taken + 1, best);
            (0..length).for_each(|j| ranks[rank(j)] += size);
        }
    }
}

/// Columns after the five 54-card blocks (own, next, partner, previous hand, all played cards).
pub const DECISION_META: [&str; 32] = [
    "seat", "level", "left_me", "left_next", "left_partner", "left_prev", "kind", "key", "len", "owner", "beat_wilds",
    "passes", "next_kind", "next_key", "partner_kind", "partner_key", "prev_kind", "prev_key", "plays", "bombs",
    "options", "turn", "tribute", "finished", "first_out", "chosen_kind", "chosen_key", "chosen_len", "chosen_wilds",
    "declarer", "entropy", "kinds",
];
pub const DECISION_DIM: usize = 5 * TYPES + DECISION_META.len();

/// Columns of a candidate row.
pub const MOVE_META: [&str; 12] = [
    "kind", "key", "len", "wilds", "side_key", "breaks", "plays_after", "bombs_after", "best_of_kind", "chosen", "rank",
    "margin",
];

#[derive(Default)]
pub struct Study {
    pub decisions: Vec<u8>,
    pub hand_id: Vec<u32>,
    pub result: Vec<i8>,  // levels the acting team actually won
    pub index: Vec<u32>,  // decision of each candidate
    pub moves: Vec<i8>,
    pub prob: Vec<f32>,   // policy probability of this exact move at temperature tau
    pub share: Vec<f32>,  // policy probability of any move of this kind
    pub deals: Vec<u8>,   // four starting hands, then level, leader, tribute, finishing order
    pub margins: Vec<i8>, // levels won by team 0
}

#[derive(Clone, Copy)]
pub struct StudyOptions {
    pub label_prob: f32,
    pub top: usize,    // most likely moves always tried, besides the best of each kind
    pub random: usize, // plus this many random others
    pub tau: f32,      // sampling temperature of play; 0 plays the most likely move
    pub tribute: f32,
}

/// Rank of the pair in a full house, 255 otherwise.
fn side_key(m: &Move, level: u8) -> u8 {
    if m.kind != FULL_HOUSE { 255 } else { m.cards[3..5].iter().map(|&c| strength(c, level)).min().unwrap() }
}

fn wilds_in(m: &Move, level: u8) -> u8 {
    m.cards().iter().filter(|&&c| c == wild_card(level)).count() as u8
}

/// Natural groups of four or more that this move leaves with fewer than four cards.
fn breaks(g: &Hand, m: &Move) -> u8 {
    let hand = &g.hands[g.current as usize];
    let size = |r: usize| hand[r * 4..r * 4 + 4].iter().sum::<u8>() - if r == g.level as usize { hand[r * 4 + 2] } else { 0 };
    let mut used = [0; 13];
    m.cards().iter().filter(|&&c| (c as usize) < SMALL_JOKER && c != wild_card(g.level)).for_each(|&c| used[c as usize >> 2] += 1);
    (0..13).filter(|&r| used[r] > 0 && size(r) >= 4 && size(r) - used[r] < 4 && m.kind != BOMB).count() as u8
}

fn describe(g: &Hand, legal: &[Move], pick: usize, tribute: bool, turn: u8, entropy: f32, out: &mut Vec<u8>) {
    let me = g.current as usize;
    for i in 0..4 {
        out.extend_from_slice(&g.hands[(me + i) % 4]);
    }
    out.extend((0..TYPES).map(|c| g.played.iter().map(|p| p[c]).sum::<u8>()));
    let last = g.last.unwrap_or(PASS_MOVE);
    let seen = |i: usize| g.recent[(me + i) % 4].map_or([255, 255], |m| [m.kind, m.key]);
    let (plays, bombs) = plan(&g.hands[me], g.level);
    let m = &legal[pick];
    let owner = if g.last.is_some() { (g.last_player + 4 - g.current) % 4 } else { 0 };
    let first = if g.finished > 0 { (g.order[0] + 4 - g.current) % 4 } else { 255 };
    let kinds = legal.iter().fold(0u32, |k, m| k | 1 << m.kind);
    let start = out.len();
    out.extend([g.current, g.level, g.left[me], g.left[(me + 1) % 4], g.left[(me + 2) % 4], g.left[(me + 3) % 4]]);
    out.extend([last.kind, last.key, last.len, owner, wilds_in(&last, g.level), g.passes]);
    (1..4).for_each(|i| out.extend(seen(i)));
    out.extend([plays, bombs, legal.len().min(255) as u8, turn, tribute as u8, g.finished, first]);
    out.extend([m.kind, m.key, m.len, wilds_in(m, g.level), g.declarer, (entropy * 100.0) as u8, kinds.count_ones() as u8]);
    debug_assert_eq!(out.len() - start, DECISION_META.len());
}

pub fn study(nets: Nets, games: usize, first_id: u32, o: StudyOptions, rng: &mut Rng) -> Study {
    let mut s = Study::default();
    let mut tribute = vec![false; games];
    let mut hands: Vec<Hand> = tribute.iter_mut().map(|t| { *t = rng.unit() < o.tribute; Hand::deal(rng, *t) }).collect();
    for (g, t) in hands.iter().zip(&tribute) {
        s.deals.extend(g.hands.concat());
        s.deals.extend([g.level, g.current, *t as u8, 0, 0, 0, 0]);
    }
    let mut turns = vec![[0u8; 4]; games];
    let (mut scored, mut legal) = (Scored::default(), Vec::new());
    let (mut branches, mut meta, mut rows) = (Vec::new(), Vec::new(), Vec::new());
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
        for (n, &i) in active.iter().enumerate() {
            let (r, g) = (scored.range(n), &mut hands[i]);
            let (moves, q) = (&scored.moves[r.clone()], &scored.q[r]);
            let pick = choose(q, o.tau, 0.0, rng);
            let me = g.current as usize;
            // Going out at once is always right, so it is not a decision worth studying.
            let can_finish = moves.iter().any(|m| m.len == g.left[me]);
            if rng.unit() < o.label_prob && !can_finish {
                let heat = if o.tau > 0.0 { o.tau } else { 1.0 };
                let top = q.iter().cloned().fold(f32::MIN, f32::max);
                let mut prob: Vec<f32> = q.iter().map(|v| ((v - top) / heat).exp()).collect();
                let sum: f32 = prob.iter().sum();
                prob.iter_mut().for_each(|p| *p /= sum);
                let entropy = -prob.iter().map(|&p| if p > 0.0 { p * p.ln() } else { 0.0 }).sum::<f32>();
                describe(g, moves, pick, tribute[i], turns[i][me], entropy.min(2.5), &mut s.decisions);
                s.hand_id.push(first_id + i as u32);
                rows.push((i, me & 1 == 0));

                let mut order: Vec<usize> = (0..q.len()).collect();
                order.sort_by(|&a, &b| q[b].total_cmp(&q[a]));
                let (mut share, mut seen) = ([0.0; 11], [false; 11]);
                moves.iter().zip(&prob).for_each(|(m, p)| share[m.kind as usize] += p);
                let mut left: Vec<usize> = Vec::new();
                let mut tried: Vec<(usize, bool)> = Vec::new();
                for (place, &a) in order.iter().enumerate() {
                    let best = !std::mem::replace(&mut seen[moves[a].kind as usize], true);
                    if best || place < o.top || a == pick { tried.push((a, best)) } else { left.push(a) }
                }
                rng.shuffle(&mut left);
                tried.extend(left.iter().take(o.random).map(|&a| (a, false)));
                for (a, best) in tried {
                    let m = &moves[a];
                    let mut next = g.clone();
                    let broken = breaks(g, m);
                    next.step(m);
                    let (plays, bombs) = plan(&next.hands[me], g.level);
                    let rank = order.iter().position(|&x| x == a).unwrap().min(127);
                    s.index.push(s.hand_id.len() as u32 - 1);
                    s.moves.extend([
                        m.kind as i8, m.key as i8, m.len as i8, wilds_in(m, g.level) as i8, side_key(m, g.level) as i8,
                        broken as i8, plays as i8, bombs as i8, best as i8, (a == pick) as i8, rank as i8, 0,
                    ]);
                    s.prob.push(prob[a]);
                    s.share.push(share[m.kind as usize]);
                    meta.push(me & 1 == 0);
                    branches.push(next);
                }
            }
            turns[i][me] = turns[i][me].saturating_add(1);
            g.step(&moves[pick]);
        }
    }
    let values = rollout(nets, &mut branches, u32::MAX, 0.0, rng);
    for (n, (v, first)) in values.iter().zip(&meta).enumerate() {
        s.moves[n * MOVE_META.len() + MOVE_META.len() - 1] = (v * 3.0).round() as i8 * if *first { 1 } else { -1 };
    }
    s.margins = hands.iter().map(|h| h.margin() as i8).collect();
    s.result = rows.iter().map(|&(i, first)| if first { s.margins[i] } else { -s.margins[i] }).collect();
    let width = 4 * TYPES + 7;
    hands.iter().enumerate().for_each(|(i, h)| s.deals[(i + 1) * width - 4..(i + 1) * width].copy_from_slice(&h.order));
    s
}
