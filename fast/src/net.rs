//! Estimates the chance of winning after each candidate move. Uses only what the mover can see.
use crate::game::*;
pub const F: usize = 487;
/// The position right after `me` makes a move: [hand, table, my played, opp1..3 played], passes, passed?
#[derive(Clone, Copy)] pub struct After { pub c: [Cards; 6], pub passes: u8, pub pass: u8 }
pub fn after(s: &State, m: Cards) -> After {
    let me = s.turn; let p = |d: usize| s.played[(me + d) & 3];
    let passes = if m == 0 { s.passes + 1 } else { 0 };
    After { c: [s.hands[me] & !m, if m == 0 { s.last } else { m }, p(0) | m, p(1), p(2), p(3)], passes: passes as u8, pass: (m == 0) as u8 }
}
#[inline] pub fn features(a: &After, mut f: impl FnMut(usize)) {
    let mut bits = |mut c: Cards, o: usize| while c != 0 { f(o + c.trailing_zeros() as usize); c &= c - 1; };
    let [h, t, mine, o1, o2, o3] = a.c; let seen = h | mine | o1 | o2 | o3;
    bits(h, 0); bits(t, 52); bits(FULL & !seen, 104); bits(o1, 156); bits(o2, 208); bits(o3, 260);
    for (i, o) in [o1, o2, o3].iter().enumerate() { f(312 + 14 * i + 13 - n(*o) as usize); }
    f(354 + a.passes as usize); f(358 + n(h) as usize);
    for r in 0..13 { let k = n((h >> (4 * r)) & 15) as usize; for j in 0..k { f(372 + 4 * r + j); } }
    f(424 + match n(t) { 5 => 4, k => k as usize }); if a.pass == 1 { f(429); }
    for s in 0..4 { f(430 + 14 * s + n(h & (0x1111111111111 << s)) as usize); }
    if five_above(h, 0).is_some() { f(486); }
}
pub struct Net { w: usize, l: Vec<(Vec<f32>, Vec<f32>)> } // per layer: one row per input, then bias
impl Net {
    pub fn load(path: &str) -> Net {
        let b = std::fs::read(path).unwrap(); let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (w, d) = (v[0] as usize, v[1] as usize); let mut i = 2; let mut l = vec![]; let mut inp = F;
        for k in 0..=d { let out = if k == d { 1 } else { w }; let m = v[i..i + inp * out].to_vec(); i += inp * out; let bi = v[i..i + out].to_vec(); i += out; l.push((m, bi)); inp = out; }
        assert_eq!(i, v.len()); Net { w, l }
    }
    pub fn logit(&self, a: &After, x: &mut Vec<f32>, y: &mut Vec<f32>) -> f32 {
        let w = self.w; x.clear(); x.extend_from_slice(&self.l[0].1);
        features(a, |i| for (o, v) in x.iter_mut().zip(&self.l[0].0[i * w..i * w + w]) { *o += v; });
        for (m, b) in &self.l[1..self.l.len() - 1] {
            y.clear(); y.extend_from_slice(b);
            for (j, &v) in x.iter().enumerate() { if v > 0.0 { for (o, k) in y.iter_mut().zip(&m[j * w..j * w + w]) { *o += v * k; } } }
            std::mem::swap(x, y);
        }
        let (m, b) = self.l.last().unwrap(); b[0] + x.iter().zip(m).map(|(v, k)| v.max(0.0) * k).sum::<f32>()
    }
}
