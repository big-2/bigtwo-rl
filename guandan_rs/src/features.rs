//! Sparse features. State and action layouts match `guandan_rl/core/features.py`.

use crate::hand::Hand;
use crate::moves::*;
use crate::plan::plan;

const KEYS: usize = 16;
pub const STATE_DIM: usize = 897;
pub const ACTION_DIM: usize = 186;
const ACT_KIND: usize = TYPES;
const ACT_KEY: usize = ACT_KIND + 11;
const ACT_TIER: usize = ACT_KEY + KEYS;
const ACT_WILDS: usize = ACT_TIER + 10;
const ACT_LEFT: usize = ACT_WILDS + 3;
const ACT_COUNTS: usize = ACT_LEFT + 28;

/// Optional extra columns: plays and bombs left by `plan`, one-hot.
pub const PLAN_DIM: usize = PLAN_PLAYS + PLAN_BOMBS;
const PLAN_PLAYS: usize = 13;
const PLAN_BOMBS: usize = 6;

fn add_plan(hand: &Counts, level: u8, at: usize, out: &mut Sparse) {
    let (plays, bombs) = plan(hand, level);
    out.add(at + (plays as usize).min(PLAN_PLAYS - 1), 1);
    out.add(at + PLAN_PLAYS + (bombs as usize).min(PLAN_BOMBS - 1), 1);
}

/// Rows of (column, value) pairs.
#[derive(Default, Clone)]
pub struct Sparse {
    pub items: Vec<(u16, f32)>,
    pub ends: Vec<usize>,
}

impl Sparse {
    pub fn clear(&mut self) {
        self.items.clear();
        self.ends.clear();
    }
    pub fn len(&self) -> usize {
        self.ends.len()
    }
    #[inline]
    pub fn add(&mut self, i: usize, v: u8) {
        if v > 0 {
            self.items.push((i as u16, v as f32));
        }
    }
    pub fn end_row(&mut self) {
        self.ends.push(self.items.len());
    }
    pub fn row(&self, i: usize) -> &[(u16, f32)] {
        &self.items[if i == 0 { 0 } else { self.ends[i - 1] }..self.ends[i]]
    }
}

fn strength_counts(cards: &Counts, level: u8) -> [u8; KEYS] {
    let mut out = [0; KEYS];
    for c in 0..TYPES {
        out[strength(c as u8, level) as usize] += cards[c];
    }
    out
}

fn add_block(out: &mut Sparse, at: &mut usize, x: &[u8]) {
    for (i, &v) in x.iter().enumerate() {
        out.add(*at + i, v);
    }
    *at += x.len();
}

/// The acting player's view (no hidden information).
pub fn state(g: &Hand, out: &mut Sparse) {
    let (me, level) = (g.current as usize, g.level);
    let own = &g.hands[me];
    let unseen: Counts = std::array::from_fn(|c| 2 - own[c] - g.played.iter().map(|p| p[c]).sum::<u8>());
    let mut at = 0;
    add_block(out, &mut at, own);
    add_block(out, &mut at, &unseen);
    add_block(out, &mut at, &strength_counts(own, level));
    add_block(out, &mut at, &strength_counts(&unseen, level));
    out.add(at + own[wild_card(level) as usize] as usize, 1);
    at += 3;
    let beat = at;
    at += TYPES + 11 + KEYS + 10;
    match &g.last {
        None => out.add(at, 1),
        Some(m) => {
            add_cards(out, beat, m.cards());
            out.add(beat + TYPES + m.kind as usize, 1);
            out.add(beat + TYPES + 11 + m.key as usize, 1);
            out.add(beat + TYPES + 11 + KEYS + m.tier() as usize, 1);
            out.add(at + (g.last_player as usize + 4 - me) % 4, 1);
        }
    }
    at += 4;
    for i in 0..3 {
        if let Some(m) = &g.recent[(me + 1 + i) % 4] {
            add_cards(out, at + i * TYPES, m.cards());
            out.add(at + 3 * TYPES + i, (m.kind == PASS) as u8);
        }
    }
    at += 3 * TYPES + 3;
    for i in 1..4 {
        add_block(out, &mut at, &g.played[(me + i) % 4]);
    }
    for i in 1..4 {
        add_block(out, &mut at, &g.known[(me + i) % 4]);
    }
    seats(g, out, &mut at);
    for _ in 0..3 {
        out.add(at + level as usize, 1); // level, own team's level, opponents' level
        at += 13;
    }
    out.add(at, (g.declarer == g.current & 1) as u8);
    out.add(at + 1, 1); // no failures at A in single hands
    out.add(at + 4, 1);
    debug_assert_eq!(at + 7, STATE_DIM);
    out.end_row();
}

fn seats(g: &Hand, out: &mut Sparse, at: &mut usize) {
    let me = g.current as usize;
    for i in 0..4 {
        out.add(*at + i * 28 + g.left[(me + i) % 4] as usize, 1);
    }
    *at += 4 * 28;
    let n = if g.done { 3 } else { g.finished as usize };
    for (place, &p) in g.order[..n].iter().enumerate() {
        out.add(*at + (p as usize + 4 - me) % 4 * 3 + place, 1);
    }
    *at += 12;
}

fn add_cards(out: &mut Sparse, at: usize, cards: &[u8]) {
    let mut i = 0;
    while i < cards.len() {
        // Equal cards need not be adjacent, so count each type at its first appearance.
        if !cards[..i].contains(&cards[i]) {
            out.add(at + cards[i] as usize, cards.iter().filter(|&&c| c == cards[i]).count() as u8);
        }
        i += 1;
    }
}

const FULL_COUNTS: usize = 4 * TYPES;
const FULL_WILDS: usize = FULL_COUNTS + 4 * KEYS * 4;
const FULL_SEATS: usize = FULL_WILDS + 4 * 3;
const FULL_BEAT: usize = FULL_SEATS + 4 * 28 + 12;
const FULL_LEVEL: usize = FULL_BEAT + 11 + KEYS + 10 + 4 + 3;
pub const FULL_DIM: usize = FULL_LEVEL + 13;
pub const FULL_PLAN_DIM: usize = FULL_DIM + 4 * PLAN_DIM + 1;

/// Every player's cards, seen from the player to act. Only for the training-time value network.
/// `plans` adds each hand's plan and whether the team to act is the one being trained against a fixed opponent.
pub fn full_state(g: &Hand, plans: Option<bool>, out: &mut Sparse) {
    let (me, level) = (g.current as usize, g.level);
    for i in 0..4 {
        let cards = &g.hands[(me + i) % 4];
        add_block(out, &mut (i * TYPES), cards);
        for (k, n) in strength_counts(cards, level).into_iter().enumerate() {
            for j in 0..n.min(4) as usize {
                out.add(FULL_COUNTS + (i * KEYS + k) * 4 + j, 1);
            }
        }
        out.add(FULL_WILDS + i * 3 + cards[wild_card(level) as usize] as usize, 1);
    }
    seats(g, out, &mut { FULL_SEATS });
    match &g.last {
        None => out.add(FULL_BEAT + 11 + KEYS + 10, 1),
        Some(m) => {
            out.add(FULL_BEAT + m.kind as usize, 1);
            out.add(FULL_BEAT + 11 + m.key as usize, 1);
            out.add(FULL_BEAT + 11 + KEYS + m.tier() as usize, 1);
            out.add(FULL_BEAT + 11 + KEYS + 10 + (g.last_player as usize + 4 - me) % 4, 1);
        }
    }
    out.add(FULL_BEAT + 11 + KEYS + 10 + 4 + g.passes.min(2) as usize, 1);
    out.add(FULL_LEVEL + level as usize, 1);
    if let Some(learner) = plans {
        for i in 0..4 {
            add_plan(&g.hands[(me + i) % 4], level, FULL_DIM + i * PLAN_DIM, out);
        }
        out.add(FULL_PLAN_DIM - 1, learner as u8);
    }
    out.end_row();
}

/// Features shared by every action of a state: strength counts as if nothing were played.
pub fn action_base(g: &Hand, counts: &mut [u8; KEYS], out: &mut Sparse) {
    *counts = strength_counts(&g.hands[g.current as usize], g.level);
    for (k, &n) in counts.iter().enumerate() {
        for j in 0..n.min(4) as usize {
            out.add(ACT_COUNTS + k * 4 + j, 1);
        }
    }
    out.end_row();
}

/// One action's own features plus corrections to the shared base.
pub fn action_delta(g: &Hand, counts: &[u8; KEYS], m: &Move, plans: bool, out: &mut Sparse) {
    let wild = wild_card(g.level);
    add_cards(out, 0, m.cards());
    out.add(ACT_KIND + m.kind as usize, 1);
    if m.kind != PASS {
        out.add(ACT_KEY + m.key as usize, 1);
    }
    out.add(ACT_TIER + m.tier() as usize, 1);
    out.add(ACT_WILDS + m.cards().iter().filter(|&&c| c == wild).count(), 1);
    out.add(ACT_LEFT + (g.left[g.current as usize] - m.len) as usize, 1);
    let mut now = *counts;
    for &c in m.cards() {
        let k = strength(c, g.level) as usize;
        now[k] -= 1;
        if now[k] < 4 {
            out.items.push(((ACT_COUNTS + k * 4 + now[k] as usize) as u16, -1.0));
        }
    }
    if plans {
        let mut rest = g.hands[g.current as usize];
        m.cards().iter().for_each(|&c| rest[c as usize] -= 1);
        add_plan(&rest, g.level, ACTION_DIM, out);
    }
    out.end_row();
}

pub fn action_dim(plans: bool) -> usize {
    if plans { ACTION_DIM + PLAN_DIM } else { ACTION_DIM }
}

/// Dense action row, for training data.
pub fn action_dense(g: &Hand, m: &Move, plans: bool, out: &mut Vec<u8>) {
    let (mut s, mut counts) = (Sparse::default(), [0; KEYS]);
    action_base(g, &mut counts, &mut s);
    action_delta(g, &counts, m, plans, &mut s);
    let at = out.len();
    out.resize(at + action_dim(plans), 0);
    for &(i, v) in &s.items {
        out[at + i as usize] = (out[at + i as usize] as i32 + v as i32) as u8;
    }
}

pub fn dense(row: &[(u16, f32)], dim: usize, out: &mut Vec<u8>) {
    let at = out.len();
    out.resize(at + dim, 0);
    for &(i, v) in row {
        out[at + i as usize] = v as u8;
    }
}
