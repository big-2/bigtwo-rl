//! Big Two with the production server's rules. Hands and moves are 52-bit masks; 0 is a pass.
pub type Cards = u64;
pub const FULL: Cards = (1 << 52) - 1;
const SUIT0: Cards = 0x1111111111111; // every rank's lowest suit

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 { // splitmix64
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize { ((self.next() >> 32) * n as u64 >> 32) as usize }
    pub fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
}
#[inline] pub fn low(c: Cards) -> Cards { c & c.wrapping_neg() }
#[inline] pub fn high(c: Cards) -> Cards { 1 << (63 - c.leading_zeros()) }
#[inline] pub fn n(c: Cards) -> u32 { c.count_ones() }
#[inline] fn nib(h: Cards, r: usize) -> u64 { (h >> (4 * r)) & 15 }
#[inline] fn lown(mut c: Cards, k: u32) -> Cards { let o = c; for _ in 0..k { c &= c - 1; } o ^ c }

/// Straight's top rank from a 13-bit rank set of size 5.
#[inline] fn top(rs: u32) -> Option<u32> {
    match rs { 0b1_1000_0000_0111 => Some(2), 0b1_0000_0000_1111 => Some(3), _ => {
        let t = rs.trailing_zeros(); if rs >> t == 31 && t <= 7 { Some(t + 4) } else { None } } }
}
#[inline] fn ranks(m: Cards) -> u32 { let mut s = 0; let mut c = m; while c != 0 { let i = c.trailing_zeros() >> 2; s |= 1 << i; c &= !(15u64 << (4 * i)); } s }
/// Strength of a five-card hand, or None if it is not one.
pub fn key5(m: Cards) -> Option<u32> {
    let s = m.trailing_zeros() & 3;
    let flush = m & !(SUIT0 << s) == 0;
    let rs = ranks(m);
    match rs.count_ones() {
        5 => { let t = top(rs);
            match (t, flush) {
                (Some(t), true) => Some(7 << 8 | s << 4 | t),
                (None, true) => Some(4 << 8 | s << 4 | (31 - rs.leading_zeros())),
                (Some(t), false) => Some(3 << 8 | (m & (15u64 << (4 * t))).trailing_zeros()),
                _ => None } }
        2 => { let a = rs.trailing_zeros(); let b = 31 - rs.leading_zeros();
            let ca = n(nib(m, a as usize)); 
            Some(match ca { 4 => 6 << 8 | a, 1 => 6 << 8 | b, 3 => 5 << 8 | a, _ => 5 << 8 | b }) }
        _ => None }
}
#[inline] pub fn key(m: Cards) -> u32 { match n(m) { 5 => key5(m).unwrap(), 3 => m.trailing_zeros() >> 2, _ => 63 - m.leading_zeros() } }

/// Weakest representative five-card hand stronger than `above`.
pub fn five_above(h: Cards, above: u32) -> Option<Cards> {
    if n(h) < 5 { return None; }
    let mut best = (u32::MAX, 0);
    let mut add = |m: Cards| { let k = key5(m).unwrap(); if k > above && (k, m) < best { best = (k, m) } };
    let rs = ranks(h);
    let mut lows = 0; let mut r = rs; while r != 0 { let i = r.trailing_zeros(); lows |= low(h & (15u64 << (4 * i))); r &= r - 1; }
    let pick = |set: u32| { let mut o = 0; let mut s = set; while s != 0 { o |= 15u64 << (4 * s.trailing_zeros()); s &= s - 1; } lows & o };
    if above < 4 << 8 || true {
        for l in 0..8 { let set = 31 << l; if rs & set == set { let m = pick(set); add(m); let t = h & (15u64 << (4 * (l + 4))); if n(t) > 1 { add(m & !(15u64 << (4 * (l + 4))) | high(t)); } } }
        for set in [0b1_1000_0000_0111u32, 0b1_0000_0000_1111] { if rs & set == set { add(pick(set)); } }
    }
    for s in 0..4 { let f = h & (SUIT0 << s); let c = n(f); if c >= 5 { add(lown(f, 5)); if c > 5 { add(f ^ lown(f, c - 5)); } } }
    for a in 0..13 { let g = h & (15u64 << (4 * a)); if n(g) < 3 { continue; }
        for b in 0..13 { let p = h & (15u64 << (4 * b)); if b != a && n(p) >= 2 { add(lown(g, 3) | lown(p, 2)); break; } }
        if n(g) == 4 && h != g { add(g | low(h ^ g)); } }
    if best.0 == u32::MAX { None } else { Some(best.1) }
}
/// Lowest n-of-a-kind stronger than `above` (compared like the server does).
#[inline] fn group_above(h: Cards, k: u32, above: Option<u32>) -> Cards {
    for r in 0..13 { let g = h & (15u64 << (4 * r)); if n(g) >= k { let m = lown(g, k); if above.map_or(true, |a| key(m) > a) { return m; } } } 0
}
/// The hand-written rule player. `next` is the next player's card count.
pub fn rule_move(h: Cards, last: Cards, next: u32) -> Cards {
    if last == 0 {
        if let Some(m) = five_above(h, 0) { return m; }
        let t = group_above(h, 3, None); let p = group_above(h, 2, None);
        let mut best = 0; let mut br = 99;
        if t != 0 && t.trailing_zeros() >> 2 < 11 { best = t; br = t.trailing_zeros() >> 2; }
        if p != 0 { let r = p.trailing_zeros() >> 2; if r < 12 && r < br { best = p; br = r; } }
        if next > 1 { let mut c = h; while c != 0 { let r = c.trailing_zeros() >> 2; let g = h & (15u64 << (4 * r)); if n(g) == 1 { if r < br { best = g; } break; } c &= !g; } }
        return if best != 0 { best } else if p != 0 && next == 1 { p } else { high(h) };
    }
    match n(last) {
        1 => { let hi = h & !(last | (last - 1)); if hi == 0 { return 0; } if next == 1 { return high(hi); }
            let mut c = hi; while c != 0 { let b = low(c); let r = b.trailing_zeros() >> 2; if n(h & (15u64 << (4 * r))) == 1 { return b; } c ^= b; } low(hi) }
        5 => five_above(h, key(last)).unwrap_or(0),
        k => group_above(h, k, Some(key(last))) }
}
/// All legal non-pass moves.
pub fn legal(h: Cards, last: Cards, first: bool, out: &mut Vec<Cards>) {
    out.clear(); let k = n(last); let above = if last == 0 { None } else { Some(key(last)) };
    let mut push = |m: Cards, key: u32| if above.map_or(true, |a| key > a) && (!first || m & 1 == 1) { out.push(m) };
    if k <= 1 { let mut c = h; while c != 0 { let b = low(c); push(b, b.trailing_zeros()); c ^= b; } }
    for want in [2u32, 3] { if k == 0 || k == want { for r in 0..13 { let g = nib(h, r); if n(g) >= want { for s in 1u64..16 { if s & !g == 0 && n(s) == want { let m = s << (4 * r); push(m, key(m)); } } } } } }
    if (k == 0 || k == 5) && n(h) >= 5 {
        let mut cs = [0u64; 13]; let mut c = h; let mut l = 0; while c != 0 { cs[l] = low(c); c ^= cs[l]; l += 1; }
        for a in 0..l { for b in a + 1..l { for d in b + 1..l { for e in d + 1..l { for f in e + 1..l { let m = cs[a] | cs[b] | cs[d] | cs[e] | cs[f]; if let Some(k) = key5(m) { push(m, k) } } } } } }
    }
}
#[derive(Clone)] pub struct State { pub hands: [Cards; 4], pub played: [Cards; 4], pub turn: usize, pub last: Cards, pub passes: u32, pub first: bool,
    /// Per player: lowest single rank, pair rank and five-card type (0 straight, 1 flush, 2 full house, 3 quads) passed on; 13 = none.
    pub low: [[u8; 3]; 4] }
impl State {
    pub fn deal(rng: &mut Rng) -> State {
        let mut d: [u8; 52] = std::array::from_fn(|i| i as u8); for i in (1..52).rev() { d.swap(i, rng.below(i + 1)); }
        let mut hands = [0; 4]; for (i, c) in d.iter().enumerate() { hands[i / 13] |= 1u64 << c; }
        let turn = hands.iter().position(|h| h & 1 == 1).unwrap();
        State { hands, played: [0; 4], turn, last: 0, passes: 0, first: true, low: [[13; 3]; 4] }
    }
    /// Returns true if the mover went out.
    #[inline] pub fn play(&mut self, m: Cards) -> bool {
        if m == 0 { if let Some((k, r)) = pass_kind(self.last) { let x = &mut self.low[self.turn][k]; *x = r.min(*x); } self.passes += 1; if self.passes == 3 { self.last = 0; self.passes = 0; } }
        else { self.hands[self.turn] ^= m; self.played[self.turn] |= m; self.last = m; self.passes = 0; self.first = false; if self.hands[self.turn] == 0 { return true; } }
        self.turn = (self.turn + 1) & 3; false
    }
}

fn pass_kind(l: Cards) -> Option<(usize, u8)> {
    let r = (l.trailing_zeros() >> 2) as u8;
    match n(l) { 1 => Some((0, r)), 2 => Some((1, r)), 5 => Some((2, if ranks(l).count_ones() == 5 { (l & !(SUIT0 << (l.trailing_zeros() & 3)) == 0) as u8 } else { 2 + (0..13).any(|r| n((l >> (4 * r)) & 15) == 4) as u8 })), _ => None }
}
