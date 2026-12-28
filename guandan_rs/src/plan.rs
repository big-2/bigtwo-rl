//! How few plays a hand needs.

use crate::moves::*;
use std::cell::RefCell;

const CACHE: usize = 1 << 16;
type Entry = (u64, (u8, u8));

thread_local! {
    static SEEN: RefCell<Vec<Entry>> = RefCell::new(vec![(0, (0, 0)); CACHE]);
}

/// Fewest plays needed to empty a hand, as (plays without bombs, bombs), minimising plays - bombs.
/// A bomb usually wins the lead back, so it pays for one weak play. Full houses count as one play.
pub fn plan(hand: &Counts, level: u8) -> (u8, u8) {
    // Rollouts meet the same hands again and again, so remember recent answers.
    let mut key = (level as u64 + 1) << 40; // clear of the 36 card bits
    for part in hand.chunks(18) {
        let word = part.iter().fold(0u64, |w, &c| w << 2 | c as u64);
        key = (key ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        key ^= key >> 29;
    }
    let key = key | 1;
    SEEN.with_borrow_mut(|seen| {
        let entry = &mut seen[(key >> 40) as usize % CACHE];
        if entry.0 != key {
            *entry = (key, solve(hand, level));
        }
        entry.1
    })
}

fn solve(hand: &Counts, level: u8) -> (u8, u8) {
    let mut natural = *hand;
    let wilds = std::mem::take(&mut natural[wild_card(level) as usize]) as usize;
    let mut best = with_wilds(&natural, wilds);
    let mut flushes: Vec<([u8; 5], usize)> = vec![];
    straight_flushes(&natural, wilds, |_, cards| {
        let mut held = [0; 5];
        held[..cards.len()].copy_from_slice(cards);
        flushes.push((held, cards.len()));
    });
    for (cards, n) in flushes {
        let mut rest = natural;
        cards[..n].iter().for_each(|&c| rest[c as usize] -= 1);
        let (p, b) = with_wilds(&rest, wilds + n - 5);
        best = better(best, (p, b + 1));
    }
    (best.0 as u8, best.1 as u8)
}

fn better(a: (i32, i32), b: (i32, i32)) -> (i32, i32) {
    if (b.0 - b.1, b.0) < (a.0 - a.1, a.0) { b } else { a }
}

/// Rank counts are packed four bits each, with rank r in nibble r.
const ONES: u64 = 0x1_1111_1111_1111;

/// (cards removed, nibbles that must hold at least the needed count) for every straight, tube and plate.
const SHAPES: [(u64, u32); 35] = {
    let mut out = [(0, 0); 35];
    let mut i = 0;
    while i < 35 {
        let (window, length, size) = if i < 10 { (i, 5, 1) } else if i < 22 { (i - 10, 3, 2) } else { (i - 22, 2, 3) };
        let mut j = 0;
        while j < length {
            let rank = if window + j == 0 { 12 } else { window + j - 1 };
            out[i].0 |= size << (rank * 4);
            j += 1;
        }
        out[i].1 = size as u32;
        i += 1;
    }
    out
};

/// Nibbles (as 0/1) holding at least `n`, for n = 1, 2, 3, 4.
#[inline]
fn at_least(x: u64) -> [u64; 4] {
    let (b0, b1, b2, b3) = (x & ONES, x >> 1 & ONES, x >> 2 & ONES, x >> 3 & ONES);
    let four = b2 | b3;
    [b0 | b1 | four, b1 | four, (b0 & b1) | four, four]
}

fn with_wilds(natural: &Counts, wilds: usize) -> (i32, i32) {
    let ranks = (0..13).fold(0u64, |x, r| x | (natural[r * 4..r * 4 + 4].iter().sum::<u8>() as u64) << (r * 4));
    let (small, big) = (natural[SMALL_JOKER], natural[BIG_JOKER]);
    let all = small == 2 && big == 2;
    // Joker pairs can ride along in a full house, single jokers cannot.
    let pairs = if all { 0 } else { (small == 2) as i32 + (big == 2) as i32 };
    let mut best = (99, 0);
    // Give each wild every possible rank in turn.
    match wilds {
        0 => pack(ranks, pairs, 0, 0, &mut best),
        1 => (0..13).for_each(|a| pack(ranks + (1 << (a * 4)), pairs, 0, 0, &mut best)),
        _ => (0..13).for_each(|a| (a..13).for_each(|b| pack(ranks + (1 << (a * 4)) + (1 << (b * 4)), pairs, 0, 0, &mut best))),
    }
    (best.0 + (small == 1) as i32 + (big == 1) as i32, best.1 + all as i32)
}

/// Try every set of straights, tubes and plates; the rest goes as groups of one rank.
fn pack(ranks: u64, pairs: i32, start: usize, taken: i32, best: &mut (i32, i32)) {
    let have = at_least(ranks);
    let n = have.map(|x| x.count_ones() as i32);
    let (single, pair, triple, bomb) = (n[0] - n[1], n[1] - n[2], n[2] - n[3], n[3]);
    *best = better(*best, (taken + single + (pair + pairs).max(triple), bomb));
    for (i, &(cards, size)) in SHAPES.iter().enumerate().skip(start) {
        let need = cards / size as u64;
        if have[size as usize - 1] & need == need {
            pack(ranks - cards, pairs, i, taken + 1, best);
        }
    }
}
