//! Combinations and canonical move generation. Mirrors `guandan_rl/core/moves.py` exactly, order included.

pub const SMALL_JOKER: usize = 52;
pub const BIG_JOKER: usize = 53;
pub const TYPES: usize = 54;
pub const LEVEL_KEY: u8 = 13;
pub const NO_KEY: i32 = -1;

pub const PASS: u8 = 0;
pub const FULL_HOUSE: u8 = 4;
pub const STRAIGHT: u8 = 5;
pub const BOMB: u8 = 8;
pub const STRAIGHT_FLUSH: u8 = 9;
pub const JOKER_BOMB: u8 = 10;

pub type Counts = [u8; TYPES];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub kind: u8,
    pub key: u8,
    pub len: u8,
    pub cards: [u8; 10],
}

pub const PASS_MOVE: Move = Move { kind: PASS, key: 0, len: 0, cards: [0; 10] };

impl Move {
    #[inline]
    pub fn cards(&self) -> &[u8] {
        &self.cards[..self.len as usize]
    }
    #[inline]
    fn new(kind: u8, key: u8) -> Self {
        Move { kind, key, len: 0, cards: [0; 10] }
    }
    #[inline]
    fn push(&mut self, card: u8) {
        self.cards[self.len as usize] = card;
        self.len += 1;
    }
    #[inline]
    fn fill(mut self, cards: &[u8], extra: u8, n: usize) -> Self {
        for &c in cards {
            self.push(c);
        }
        for _ in 0..n {
            self.push(extra);
        }
        self
    }
    #[inline]
    pub fn tier(&self) -> u8 {
        tier(self.kind, self.len)
    }
}

#[inline]
pub fn tier(kind: u8, len: u8) -> u8 {
    match kind {
        JOKER_BOMB => 9,
        STRAIGHT_FLUSH => 3,
        BOMB if len <= 5 => len - 3,
        BOMB => len - 2,
        _ => 0,
    }
}

#[inline]
pub fn wild_card(level: u8) -> u8 {
    level * 4 + 2
}

/// Comparison key of a card played as a single.
#[inline]
pub fn strength(card: u8, level: u8) -> u8 {
    if card as usize >= SMALL_JOKER {
        card - SMALL_JOKER as u8 + 14
    } else if card >> 2 == level {
        LEVEL_KEY
    } else {
        card >> 2
    }
}

/// Rank `i` of the window that ends at `top` (the ace also counts below 2).
#[inline]
fn window_rank(window: usize, i: usize) -> usize {
    if window + i == 0 { 12 } else { window + i - 1 }
}

/// Calls `f(top rank, natural cards, count)` for every makeable straight flush.
pub fn straight_flushes(natural: &Counts, wilds: usize, mut f: impl FnMut(u8, &[u8])) {
    for suit in 0..4usize {
        let mut held = 0u32; // bit 0 = ace low, bit r + 1 = rank r
        for r in 0..13 {
            held |= ((natural[r * 4 + suit] > 0) as u32) << (r + 1);
        }
        held |= held >> 13;
        for w in 0..10usize {
            let bits = (held >> w) & 31;
            if bits.count_ones() as usize + wilds < 5 {
                continue;
            }
            let (mut cards, mut n) = ([0u8; 5], 0);
            for i in 0..5 {
                if bits >> i & 1 == 1 {
                    cards[n] = (window_rank(w, i) * 4 + suit) as u8;
                    n += 1;
                }
            }
            f(window_rank(w, 4) as u8, &cards[..n]);
        }
    }
}

/// Bit set of cards that belong to some makeable straight flush.
pub fn flush_cards(natural: &Counts, wilds: usize) -> u64 {
    let mut out = 0;
    straight_flushes(natural, wilds, |_, cards| cards.iter().for_each(|&c| out |= 1u64 << c));
    out
}

struct Holding {
    cards: [[u8; 8]; 13],
    num: [usize; 13],
    wilds: usize,
    wild: u8,
    level: usize,
}

impl Holding {
    /// Append `size` equal-rank cards; returns false if impossible.
    #[inline]
    fn can_group(&self, rank: usize, size: usize) -> bool {
        size.saturating_sub(self.num[rank]) <= self.wilds && (self.num[rank] > 0 || rank == self.level)
    }
    #[inline]
    fn group(&self, m: Move, rank: usize, size: usize) -> Move {
        let own = size.min(self.num[rank]);
        m.fill(&self.cards[rank][..own], self.wild, size - own)
    }
}

/// Generate canonical legal moves; `prev` is the move to beat (`None` when leading).
pub fn legal_moves(counts: &Counts, level: u8, prev: Option<&Move>, out: &mut Vec<Move>) {
    out.clear();
    let wild = wild_card(level);
    let mut natural = *counts;
    let wilds = std::mem::take(&mut natural[wild as usize]) as usize;
    let prev_kind = prev.map_or(PASS, |p| p.kind);
    let prev_tier = prev.map_or(0, |p| p.tier());
    let min_key = prev.map_or(NO_KEY, |p| p.key as i32);
    let leading = prev.is_none();

    let in_flush = flush_cards(&natural, wilds);
    let mut h = Holding { cards: [[0; 8]; 13], num: [0; 13], wilds, wild, level: level as usize };
    for rank in 0..13 {
        // Cards least useful for straight flushes first, spare duplicates next.
        for class in 0..3 {
            for c in rank * 4..rank * 4 + 4 {
                let flush = in_flush >> c & 1 == 1;
                let this = if !flush { 0 } else if natural[c] == 1 { 2 } else { 1 };
                if this == class {
                    for _ in 0..natural[c] {
                        h.cards[rank][h.num[rank]] = c as u8;
                        h.num[rank] += 1;
                    }
                }
            }
        }
    }
    let key = |r: usize| if r == level as usize { LEVEL_KEY } else { r as u8 };

    if prev_tier == 0 {
        for size in 1..=3usize {
            let kind = size as u8;
            if !leading && prev_kind != kind {
                continue;
            }
            for r in 0..13 {
                if key(r) as i32 > min_key && h.can_group(r, size) {
                    out.push(h.group(Move::new(kind, key(r)), r, size));
                }
            }
            for joker in [SMALL_JOKER, BIG_JOKER] {
                let k = (joker - SMALL_JOKER) as u8 + 14;
                if k as i32 > min_key && natural[joker] as usize >= size {
                    out.push(Move::new(kind, k).fill(&[], joker as u8, size));
                }
            }
        }
        if leading || prev_kind == FULL_HOUSE {
            for r in 0..13 {
                if key(r) as i32 <= min_key || !h.can_group(r, 3) {
                    continue;
                }
                let spare = wilds - 3usize.saturating_sub(h.num[r]);
                let triple = h.group(Move::new(FULL_HOUSE, key(r)), r, 3);
                for p in 0..13 {
                    if p != r && h.can_group(p, 2) && 2usize.saturating_sub(h.num[p]) <= spare {
                        out.push(h.group(triple, p, 2));
                    }
                }
                for joker in [SMALL_JOKER, BIG_JOKER] {
                    if natural[joker] == 2 {
                        out.push(triple.fill(&[], joker as u8, 2));
                    }
                }
            }
        }
        for (i, (length, size)) in [(5usize, 1usize), (3, 2), (2, 3)].into_iter().enumerate() {
            let kind = STRAIGHT + i as u8;
            if leading || prev_kind == kind {
                sequences(&h, kind, length, size, min_key, out);
            }
        }
    }

    for r in 0..13 {
        for size in 4..=(h.num[r] + wilds) {
            let t = tier(BOMB, size as u8);
            if (t > prev_tier || (t == prev_tier && key(r) as i32 > min_key)) && h.can_group(r, size) {
                out.push(h.group(Move::new(BOMB, key(r)), r, size));
            }
        }
    }
    if prev_tier <= 3 {
        straight_flushes(&natural, wilds, |k, cards| {
            if prev_tier < 3 || k as i32 > min_key {
                out.push(Move::new(STRAIGHT_FLUSH, k).fill(cards, wild, 5 - cards.len()));
            }
        });
    }
    if natural[SMALL_JOKER] == 2 && natural[BIG_JOKER] == 2 {
        out.push(Move::new(JOKER_BOMB, 0).fill(&[52, 52, 53, 53], 0, 0));
    }
    if !leading {
        out.push(PASS_MOVE);
    }
}

fn sequences(h: &Holding, kind: u8, length: usize, size: usize, min_key: i32, out: &mut Vec<Move>) {
    for w in 0..(15 - length) {
        let top = window_rank(w, length - 1);
        if top as i32 <= min_key {
            continue;
        }
        let missing: usize = (0..length).map(|i| size.saturating_sub(h.num[window_rank(w, i)])).sum();
        if missing > h.wilds {
            continue;
        }
        let mut m = Move::new(kind, top as u8);
        for i in 0..length {
            let r = window_rank(w, i);
            m = m.fill(&h.cards[r][..size.min(h.num[r])], 0, 0);
        }
        if kind == STRAIGHT && m.cards().iter().all(|c| c & 3 == m.cards[0] & 3) {
            // All one suit would be a straight flush: swap in another suit or skip.
            let mut swap = None;
            'find: for (i, &old) in m.cards().iter().enumerate() {
                let r = (old >> 2) as usize;
                for &c in &h.cards[r][..h.num[r]] {
                    if c & 3 != old & 3 {
                        swap = Some((i, c));
                        break 'find;
                    }
                }
            }
            match swap {
                Some((i, c)) => m.cards[i] = c,
                None => continue,
            }
        }
        out.push(m.fill(&[], h.wild, missing));
    }
}
