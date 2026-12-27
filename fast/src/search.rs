use crate::game::*;
#[derive(Clone, Copy)] pub struct Cfg { pub deals: usize, pub fives: usize, pub flair: f32, pub mem: u8 } // mem: 0 full, 1 high cards only, 2 sees all hands
pub fn playout(mut s: State) -> (usize, [Cards; 4]) { loop { let t = s.turn; let m = rule_move(s.hands[t], s.last, n(s.hands[(t + 1) & 3])); if s.play(m) { return (t, s.hands); } } }
/// Hidden hands consistent with what `me` remembers.
pub fn guess(s: &State, me: usize, mem: u8, rng: &mut Rng) -> [Cards; 4] {
    if mem == 2 { return s.hands; }
    let all = s.played.iter().fold(0, |a, b| a | b);
    let gone = if mem == 1 { s.played[me] | s.last | all & !((1 << 36) - 1) } else { all };
    let mut u = [0u8; 52]; let mut l = 0; let mut c = FULL & !gone & !s.hands[me]; while c != 0 { u[l] = c.trailing_zeros() as u8; c &= c - 1; l += 1; }
    let mut out = [0; 4]; out[me] = s.hands[me]; let mut i = 0;
    for d in 1..4 { let p = (me + d) & 3; for _ in 0..n(s.hands[p]) { let j = i + rng.below(l - i); u.swap(i, j); out[p] |= 1u64 << u[i]; i += 1; } } out
}
pub fn candidates(h: Cards, s: &State, fives: usize) -> Vec<Cards> {
    let mut l = Vec::new(); legal(h, s.last, s.first, &mut l);
    if let Some(&m) = l.iter().find(|m| **m == h) { return vec![m]; }
    let mut f: Vec<Cards> = l.iter().copied().filter(|m| n(*m) == 5).collect(); l.retain(|m| n(*m) != 5);
    if f.len() > fives { f.sort_by_key(|m| (key(*m), *m)); let st = (f.len() - 1) as f64 / (fives - 1) as f64; f = (0..fives).map(|i| f[(i as f64 * st).round() as usize]).collect(); }
    if s.last != 0 { l.insert(0, 0); } l.extend(f); l
}
pub fn potential(k: Cards) -> u32 { 2 * five_above(k, 0).is_some() as u32 + n(k >> 48) }
pub fn choose(s: &State, cfg: Cfg, rng: &mut Rng) -> Cards {
    let me = s.turn; let h = s.hands[me]; let c = candidates(h, s, cfg.fives); if c.len() == 1 { return c[0]; }
    let mut v = vec![0f32; c.len()]; let deals = if cfg.mem == 2 { 1 } else { cfg.deals };
    for _ in 0..deals { let hands = guess(s, me, cfg.mem, rng); for (i, m) in c.iter().enumerate() { let mut t = s.clone(); t.hands = hands; t.play(*m); let (w, left) = playout(t); v[i] += if w == me { 1.0 } else { -0.02 * n(left[me]) as f32 }; } }
    for x in v.iter_mut() { *x /= deals as f32; }
    pick(h, &c, &v, cfg.flair)
}
pub fn pick(h: Cards, c: &[Cards], v: &[f32], flair: f32) -> Cards {
    let mut b = 0; for i in 1..c.len() { if (v[i], n(c[i])) > (v[b], n(c[b])) { b = i; } }
    if flair <= 0.0 || v[b] >= 1.0 { return c[b]; }
    let sc = |i: usize| (potential(h & !c[i]), v[i], n(c[i])); let mut p = b; for i in 0..c.len() { if v[i] >= v[b] - flair && sc(i) > sc(p) { p = i; } } c[p]
}
