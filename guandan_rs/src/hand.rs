//! State of one hand, dealing and the tribute exchange. Mirrors `core/game.py` and `core/match.py`.

use crate::moves::*;

/// xoshiro256++ seeded with splitmix64.
#[derive(Clone)]
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        Rng(std::array::from_fn(|_| {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }))
    }
    #[inline]
    pub fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) * n as u64 >> 32) as usize
    }
    /// Uniform in [0, 1).
    #[inline]
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            x.swap(i, self.below(i + 1));
        }
    }
}

#[derive(Clone)]
pub struct Hand {
    pub hands: [Counts; 4],
    pub known: [Counts; 4],
    pub played: [Counts; 4],
    pub left: [u8; 4],
    pub level: u8,
    pub declarer: u8,
    pub current: u8,
    pub last: Option<Move>,
    pub last_player: u8,
    pub recent: [Option<Move>; 4],
    pub passes: u8,
    pub order: [u8; 4],
    pub finished: u8,
    pub done: bool,
}

impl Hand {
    pub fn new(hands: [Counts; 4], level: u8, leader: u8, known: [Counts; 4], declarer: u8) -> Self {
        Hand {
            left: std::array::from_fn(|p| hands[p].iter().sum()),
            hands,
            known,
            played: [[0; TYPES]; 4],
            level,
            declarer,
            current: leader,
            last: None,
            last_player: 0,
            recent: [None; 4],
            passes: 0,
            order: [0; 4],
            finished: 0,
            done: false,
        }
    }

    /// Random level and leader; optionally after a tribute exchange from a random previous result.
    pub fn deal(rng: &mut Rng, tribute: bool) -> Self {
        let mut deck: [u8; 108] = std::array::from_fn(|i| (i / 2) as u8);
        rng.shuffle(&mut deck);
        let mut hands = [[0u8; TYPES]; 4];
        for (i, &c) in deck.iter().enumerate() {
            hands[i / 27][c as usize] += 1;
        }
        let level = rng.below(13) as u8;
        let (mut leader, mut known) = (rng.below(4) as u8, [[0; TYPES]; 4]);
        if tribute {
            let mut order = [0u8, 1, 2, 3];
            rng.shuffle(&mut order);
            leader = exchange_tribute(&mut hands, &order, level, &mut known);
        }
        Hand::new(hands, level, leader, known, leader & 1)
    }

    #[inline]
    pub fn legal(&self, out: &mut Vec<Move>) {
        legal_moves(&self.hands[self.current as usize], self.level, self.last.as_ref(), out);
    }

    pub fn step(&mut self, m: &Move) {
        let p = self.current as usize;
        self.recent[p] = Some(*m);
        if m.kind == PASS {
            self.passes += 1;
        } else {
            for &c in m.cards() {
                let c = c as usize;
                self.hands[p][c] -= 1;
                self.played[p][c] += 1;
                self.known[p][c] = self.known[p][c].saturating_sub(1);
            }
            self.left[p] -= m.len;
            (self.last, self.last_player, self.passes) = (Some(*m), p as u8, 0);
            if self.left[p] == 0 {
                self.order[self.finished as usize] = p as u8;
                self.finished += 1;
                if self.finished == 3 || (self.finished == 2 && (self.order[0] ^ self.order[1]) & 1 == 0) {
                    let mut n = self.finished as usize;
                    for q in 0..4u8 {
                        if !self.order[..n].contains(&q) {
                            self.order[n] = q;
                            n += 1;
                        }
                    }
                    self.done = true;
                    return;
                }
            }
        }
        let others = (0..4).filter(|&q| self.left[q] > 0 && q as u8 != self.last_player).count();
        if self.passes as usize >= others {
            // Trick over. If the winner has gone out, their partner takes the lead.
            let w = self.last_player;
            self.current = if self.left[w as usize] > 0 { w } else { (w + 2) % 4 };
            self.last = None;
            self.passes = 0;
            return;
        }
        loop {
            self.current = (self.current + 1) % 4;
            if self.left[self.current as usize] > 0 {
                return;
            }
        }
    }

    /// Levels won by team 0 (negative if team 1 won), once done.
    pub fn margin(&self) -> i32 {
        let partner = (self.order[0] + 2) % 4;
        let place = self.order.iter().position(|&p| p == partner).unwrap() as i32;
        if self.order[0] & 1 == 0 { 4 - place } else { place - 4 }
    }

    /// Replace the cards the acting player cannot see with a random consistent deal.
    pub fn resample_hidden(&mut self, viewer: usize, rng: &mut Rng) {
        let (mut pool, mut n) = ([0u8; 108], 0);
        for c in 0..TYPES {
            let mut total = 0;
            for p in 0..4 {
                if p != viewer {
                    total += self.hands[p][c] - self.known[p][c];
                }
            }
            for _ in 0..total {
                pool[n] = c as u8;
                n += 1;
            }
        }
        rng.shuffle(&mut pool[..n]);
        let mut next = 0;
        for p in (0..4).filter(|&p| p != viewer) {
            self.hands[p] = self.known[p];
            let need = self.left[p] - self.known[p].iter().sum::<u8>();
            for _ in 0..need {
                self.hands[p][pool[next] as usize] += 1;
                next += 1;
            }
        }
    }
}

fn flush_set(hand: &Counts, level: u8) -> u64 {
    let mut natural = *hand;
    let wilds = std::mem::take(&mut natural[wild_card(level) as usize]) as usize;
    flush_cards(&natural, wilds)
}

/// Highest non-wild card; equal cards are chosen to keep straight flushes.
fn tribute_card(hand: &Counts, level: u8) -> u8 {
    let keep = flush_set(hand, level);
    let (mut best, mut best_score) = (0, -1);
    for c in 0..TYPES as u8 {
        if hand[c as usize] > 0 && c != wild_card(level) {
            let score = strength(c, level) as i32 * 2 + (keep >> c & 1 == 0) as i32;
            if score > best_score {
                (best, best_score) = (c, score);
            }
        }
    }
    best
}

/// Lowest card of rank ten or less that breaks as little as possible.
fn return_card(hand: &Counts, level: u8) -> u8 {
    let (keep, wild) = (flush_set(hand, level), wild_card(level));
    let held = (0..TYPES as u8).filter(|&c| hand[c as usize] > 0 && c != wild);
    let cost = |c: u8| {
        let r = (c >> 2) as usize;
        let size = if (c as usize) < SMALL_JOKER { hand[r * 4..r * 4 + 4].iter().sum() } else { 9u8 };
        (keep >> c & 1 == 1, r == level as usize, size, strength(c, level), c & 3 == 2)
    };
    let low = held.clone().filter(|&c| c >> 2 <= 8).min_by_key(|&c| cost(c));
    low.unwrap_or_else(|| held.min_by_key(|&c| strength(c, level)).unwrap())
}

/// One tribute: who paid whom, the card paid and the card returned.
#[derive(Clone, Copy)]
pub struct Tribute {
    pub giver: usize,
    pub receiver: usize,
    pub paid: u8,
    pub back: u8,
}

pub fn exchange_tribute(hands: &mut [Counts; 4], order: &[u8; 4], level: u8, known: &mut [Counts; 4]) -> u8 {
    exchange_tribute_with(hands, order, level, known, |_, _| None).0
}

/// Cards a player may give back: ten or lower and not wild, or their lowest card if there is none.
pub fn return_options(hand: &Counts, level: u8) -> Vec<u8> {
    let held = (0..TYPES as u8).filter(|&c| hand[c as usize] > 0 && c != wild_card(level));
    let low: Vec<u8> = held.clone().filter(|&c| c >> 2 <= 8).collect();
    if low.is_empty() { held.min_by_key(|&c| strength(c, level)).into_iter().collect() } else { low }
}

/// `choose(receiver, hand)` may pick the card to give back; None leaves it to the engine.
pub fn exchange_tribute_with(
    hands: &mut [Counts; 4], order: &[u8; 4], level: u8, known: &mut [Counts; 4],
    choose: impl Fn(usize, &Counts) -> Option<u8>,
) -> (u8, Vec<Tribute>) {
    let [first, second, third, last] = *order;
    let double = (first ^ second) & 1 == 0;
    let mut givers = if double { vec![third, last] } else { vec![last] };
    if givers.iter().map(|&g| hands[g as usize][BIG_JOKER]).sum::<u8>() == 2 {
        return (first, vec![]); // anti-tribute
    }
    let paid: [u8; 4] = std::array::from_fn(|p| tribute_card(&hands[p], level));
    givers.sort_by_key(|&g| (-(strength(paid[g as usize], level) as i32), (g + 4 - first) % 4));
    let pairs: Vec<(usize, usize)> = givers.iter().zip([first, second]).map(|(&g, r)| (g as usize, r as usize)).collect();
    for &(g, r) in &pairs {
        hands[g][paid[g] as usize] -= 1;
        hands[r][paid[g] as usize] += 1;
        known[r][paid[g] as usize] += 1;
    }
    let mut done = vec![];
    for &(g, r) in &pairs {
        let back = choose(r, &hands[r]).unwrap_or_else(|| return_card(&hands[r], level));
        hands[r][back as usize] -= 1;
        hands[g][back as usize] += 1;
        known[g][back as usize] += 1;
        done.push(Tribute { giver: g, receiver: r, paid: paid[g], back });
    }
    for p in 0..4 {
        for c in 0..TYPES {
            known[p][c] = known[p][c].min(hands[p][c]);
        }
    }
    (givers[0], done)
}
