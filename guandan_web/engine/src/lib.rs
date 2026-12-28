//! Guandan in the browser: the training engine and networks behind a small JSON interface.
//!
//! The page keeps the position (`Hand` as JSON) and the list of moves; the engine keeps nothing but the current
//! game and the loaded networks, so any worker can be handed the same game.
#![allow(dead_code)]

#[path = "../../../guandan_rs/src/features.rs"]
mod features;
#[path = "../../../guandan_rs/src/hand.rs"]
mod hand;
#[path = "../../../guandan_rs/src/moves.rs"]
mod moves;
#[path = "../../../guandan_rs/src/net.rs"]
mod net;
#[path = "../../../guandan_rs/src/plan.rs"]
mod plan;
#[path = "../../../guandan_rs/src/sim.rs"]
mod sim;

use hand::{exchange_tribute_with, return_options, Hand, Rng};
use moves::*;
use net::{PolicyNet, Weights};
use serde_json::{json, Value};
use sim::{choose, rollout, settle, Nets, Scored, Seats};
use std::cell::RefCell;
use std::collections::HashMap;

const ROLLOUT_TAU: f32 = 0.5;
type Res<T> = Result<T, String>;

#[derive(Default)]
struct App {
    nets: HashMap<String, PolicyNet>,
    game: Option<Hand>,
}

thread_local! {
    static APP: RefCell<App> = RefCell::default();
}

// ---- JSON ----

fn num(v: &Value, name: &str) -> Res<u64> {
    v[name].as_u64().ok_or(format!("missing number {name}"))
}

fn text<'a>(v: &'a Value, name: &str) -> Res<&'a str> {
    v[name].as_str().ok_or(format!("missing text {name}"))
}

fn bytes(v: &Value) -> Vec<u8> {
    v.as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u8).collect()).unwrap_or_default()
}

fn cards_of(c: &Counts) -> Vec<u8> {
    (0..TYPES as u8).flat_map(|i| std::iter::repeat(i).take(c[i as usize] as usize)).collect()
}

fn counts_of(cards: &[u8]) -> Counts {
    let mut out = [0; TYPES];
    cards.iter().filter(|&&c| (c as usize) < TYPES).for_each(|&c| out[c as usize] += 1);
    out
}

fn four(v: &Value) -> [Counts; 4] {
    std::array::from_fn(|p| counts_of(&bytes(&v[p])))
}

fn move_json(m: &Move) -> Value {
    json!({"kind": m.kind, "key": m.key, "cards": m.cards()})
}

fn move_from(v: &Value) -> Res<Move> {
    let cards = bytes(&v["cards"]);
    if cards.len() > 10 {
        return Err("too many cards".into());
    }
    let mut m = Move { kind: num(v, "kind")? as u8, key: num(v, "key")? as u8, len: cards.len() as u8, cards: [0; 10] };
    m.cards[..cards.len()].copy_from_slice(&cards);
    Ok(m)
}

fn hand_json(g: &Hand) -> Value {
    let recent: Vec<Value> = g.recent.iter().map(|m| m.as_ref().map_or(Value::Null, move_json)).collect();
    json!({
        "hands": g.hands.each_ref().map(cards_of), "known": g.known.each_ref().map(cards_of),
        "played": g.played.each_ref().map(cards_of), "left": g.left, "level": g.level, "declarer": g.declarer,
        "current": g.current, "last": g.last.as_ref().map(move_json), "lastPlayer": g.last_player, "recent": recent,
        "passes": g.passes, "order": g.order, "finished": g.finished, "done": g.done,
        "margin": if g.done { g.margin() } else { 0 },
    })
}

fn hand_from(v: &Value) -> Res<Hand> {
    let mut g = Hand::new(
        four(&v["hands"]), num(v, "level")? as u8 % 13, num(v, "current")? as u8 % 4, four(&v["known"]),
        num(v, "declarer")? as u8 & 1,
    );
    g.played = four(&v["played"]);
    if v["last"].is_object() {
        g.last = Some(move_from(&v["last"])?);
    }
    g.last_player = num(v, "lastPlayer")? as u8 % 4;
    for p in 0..4 {
        if v["recent"][p].is_object() {
            g.recent[p] = Some(move_from(&v["recent"][p])?);
        }
    }
    g.passes = num(v, "passes")? as u8;
    let order = bytes(&v["order"]);
    if order.len() == 4 {
        g.order.copy_from_slice(&order);
    }
    g.finished = num(v, "finished")? as u8;
    g.done = v["done"].as_bool().unwrap_or(false);
    Ok(g)
}

// ---- Rules for hand-picked cards ----

fn beats(m: &Move, last: Option<&Move>) -> bool {
    let Some(p) = last else { return true };
    let (a, b) = (m.tier(), p.tier());
    if a > 0 || b > 0 { a > b || (a == b && m.key > p.key) } else { m.kind == p.kind && m.key > p.key }
}

/// Everything these exact cards can be declared as. Mirrors `interpret` in `core/moves.py`.
fn interpret(cards: &[u8], level: u8) -> Vec<Move> {
    let mut cards = cards.to_vec();
    cards.sort();
    let (n, mut out) = (cards.len(), vec![]);
    if n == 0 || n > 10 {
        return out;
    }
    let mut add = |kind: u8, key: u8| {
        let mut m = Move { kind, key, len: n as u8, cards: [0; 10] };
        m.cards[..n].copy_from_slice(&cards);
        out.push(m);
    };
    if cards == [52, 52, 53, 53] {
        add(JOKER_BOMB, 0);
        return out;
    }
    let wild = wild_card(level);
    let jokers: Vec<u8> = cards.iter().copied().filter(|&c| c as usize >= SMALL_JOKER).collect();
    let natural: Vec<u8> = cards.iter().copied().filter(|&c| c != wild && (c as usize) < SMALL_JOKER).collect();
    let mut have = [0usize; 13];
    natural.iter().for_each(|&c| have[(c >> 2) as usize] += 1);
    let distinct: Vec<usize> = (0..13).filter(|&r| have[r] > 0).collect();
    let key = |r: usize| if r == level as usize { LEVEL_KEY } else { r as u8 };
    if !jokers.is_empty() {
        if jokers.iter().any(|&j| j != jokers[0]) {
            return out;
        }
        if jokers.len() == n && n <= 2 {
            add(n as u8, jokers[0] - SMALL_JOKER as u8 + 14);
        } else if n == 5 && jokers.len() == 2 && distinct.len() == 1 {
            add(FULL_HOUSE, key(distinct[0]));
        }
        return out;
    }
    if distinct.len() <= 1 {
        let k = distinct.first().map_or(LEVEL_KEY, |&r| key(r));
        add(if n <= 3 { n as u8 } else { BOMB }, k);
    }
    if n == 5 {
        // Without a second natural rank, two wilds form a pair of level cards.
        let mut two = distinct.clone();
        if two.len() <= 1 && !two.contains(&(level as usize)) {
            two.push(level as usize);
            two.sort();
        }
        if two.len() == 2 {
            for (t, p) in [(two[0], two[1]), (two[1], two[0])] {
                if (have[t] > 0 || t == level as usize) && have[t] <= 3 && have[p] <= 2 {
                    add(FULL_HOUSE, key(t));
                }
            }
        }
        let suited = natural.iter().all(|&c| c & 3 == natural[0] & 3);
        windows(5, 1, &have, |top| add(if suited { STRAIGHT_FLUSH } else { STRAIGHT }, top));
    } else if n == 6 {
        windows(3, 2, &have, |top| add(STRAIGHT + 1, top));
        windows(2, 3, &have, |top| add(STRAIGHT + 2, top));
    }
    out
}

/// Calls `f(top rank)` for every run of `length` ranks that holds all of `have` with at most `size` each.
fn windows(length: usize, size: usize, have: &[usize; 13], mut f: impl FnMut(u8)) {
    for w in 0..15 - length {
        let ranks: Vec<usize> = (0..length).map(|i| if w + i == 0 { 12 } else { w + i - 1 }).collect();
        if (0..13).all(|r| have[r] <= if ranks.contains(&r) { size } else { 0 }) {
            f(ranks[length - 1] as u8);
        }
    }
}

/// A canonical move the network treats the same: same meaning, same ranks, same wilds.
fn same_play(a: &Move, b: &Move, level: u8) -> bool {
    let ranks = |m: &Move| {
        let mut r: Vec<u8> = m.cards().iter().map(|&c| if c == wild_card(level) { 99 } else { strength(c, level) }).collect();
        r.sort();
        r
    };
    a.kind == b.kind && a.key == b.key && a.len == b.len && ranks(a) == ranks(b)
}

fn check_legal(g: &Hand, m: &Move) -> Res<()> {
    if g.done {
        return Err("the hand is over".into());
    }
    if m.kind == PASS && m.len == 0 {
        return if g.last.is_some() { Ok(()) } else { Err("you have the lead".into()) };
    }
    let (held, used) = (&g.hands[g.current as usize], counts_of(m.cards()));
    if (0..TYPES).any(|c| used[c] > held[c]) {
        return Err("you do not hold those cards".into());
    }
    if !interpret(m.cards(), g.level).iter().any(|x| x.kind == m.kind && x.key == m.key) {
        return Err("not a combination".into());
    }
    if !beats(m, g.last.as_ref()) {
        return Err("too low".into());
    }
    Ok(())
}

fn play(g: &mut Hand, m: &Move) -> Res<()> {
    check_legal(g, m)?;
    g.step(m);
    Ok(())
}

// ---- Networks ----

fn half(h: u16) -> f32 {
    let (sign, exp, frac) = ((h >> 15) as u32, (h >> 10 & 31) as u32, (h & 1023) as u32);
    let small = frac as f32 / (1 << 24) as f32;
    match exp {
        0 => if sign == 1 { -small } else { small },
        _ => f32::from_bits(sign << 31 | (exp + 112) << 23 | frac << 13),
    }
}

/// File layout: u32 header length, JSON [[name, shape], ...], then half-precision floats.
fn read_net(data: &[u8]) -> Res<PolicyNet> {
    let bad = || "bad network file".to_string();
    let n = u32::from_le_bytes(data.get(..4).ok_or_else(bad)?.try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(data.get(4..4 + n).ok_or_else(bad)?).map_err(|e| e.to_string())?;
    let (mut at, mut weights) = (4 + n, Weights::new());
    for item in header.as_array().ok_or_else(bad)? {
        let shape: Vec<usize> = item[1].as_array().ok_or_else(bad)?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        let size = shape.iter().product::<usize>() * 2;
        let part = data.get(at..at + size).ok_or_else(bad)?;
        at += size;
        let x = part.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect();
        weights.insert(item[0].as_str().ok_or_else(bad)?.to_string(), (shape, x));
    }
    PolicyNet::load(&weights)
}

/// Scores for `moves` as probabilities.
fn odds(net: &PolicyNet, g: &Hand, moves: &[Move]) -> Vec<f32> {
    let mut s = Scored::new(net);
    s.push(g, moves);
    s.run(net);
    let top = s.q.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = s.q.iter().map(|&q| (q - top).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

fn legal(g: &Hand) -> Vec<Move> {
    let mut out = vec![];
    g.legal(&mut out);
    out
}

fn after(g: &Hand, m: &Move) -> (u8, u8) {
    let mut rest = g.hands[g.current as usize];
    m.cards().iter().for_each(|&c| rest[c as usize] -= 1);
    plan::plan(&rest, g.level)
}

/// All moves with the network's odds, best first. `extra` is a hand-picked move to score exactly as played.
fn advise(net: &PolicyNet, g: &Hand, extra: Option<Move>) -> Value {
    let mut moves = legal(g);
    let mut yours = None;
    if let Some(m) = extra {
        match moves.iter().position(|x| same_play(x, &m, g.level)) {
            Some(i) => (moves[i], yours) = (m, Some(i)),
            None => {
                moves.push(m);
                yours = Some(moves.len() - 1);
            }
        }
    }
    let p = odds(net, g, &moves);
    let mut order: Vec<usize> = (0..moves.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    let now = plan::plan(&g.hands[g.current as usize], g.level);
    let list: Vec<Value> = order
        .iter()
        .map(|&i| {
            let (mut v, (plays, bombs)) = (move_json(&moves[i]), after(g, &moves[i]));
            v["p"] = json!(p[i]);
            v["plays"] = json!(plays);
            v["bombs"] = json!(bombs);
            v
        })
        .collect();
    json!({"moves": list, "yours": yours.map(|y| order.iter().position(|&i| i == y)), "plays": now.0, "bombs": now.1})
}

/// Split a hand into the fewest plays (minus bombs).
fn arrange(hand: &Counts, level: u8) -> Vec<Move> {
    let (mut rest, mut out) = (*hand, vec![]);
    while rest.iter().any(|&n| n > 0) {
        let (plays, bombs) = plan::plan(&rest, level);
        let mut moves = vec![];
        legal_moves(&rest, level, None, &mut moves);
        let wild = wild_card(level);
        let good = moves.into_iter().filter(|m| {
            let mut r = rest;
            m.cards().iter().for_each(|&c| r[c as usize] -= 1);
            let (p, b) = if r.iter().all(|&n| n == 0) { (0, 0) } else { plan::plan(&r, level) };
            // `plan` counts plays without bombs.
            (p + (m.tier() == 0) as u8, b + (m.tier() > 0) as u8) == (plays, bombs)
        });
        // Big plays first, so that what is left keeps its shape; no wilds where they are not needed.
        let best = good.max_by_key(|m| (m.tier() > 0, m.len, m.cards().iter().filter(|&&c| c == wild).count() == 0, 20 - m.key));
        let Some(m) = best else {
            // `plan` and `legal_moves` should agree; fall back to single cards if they do not.
            for c in cards_of(&rest) {
                out.extend(interpret(&[c], level));
            }
            return out;
        };
        m.cards().iter().for_each(|&c| rest[c as usize] -= 1);
        out.push(m);
    }
    out
}

// ---- Practice spots ----

fn rotate(g: &Hand, me: usize) -> Hand {
    let at = |p: usize| (p + me) % 4;
    let seat = |p: u8| ((p as usize + 4 - me) % 4) as u8;
    let mut r = g.clone();
    r.hands = std::array::from_fn(|p| g.hands[at(p)]);
    r.known = std::array::from_fn(|p| g.known[at(p)]);
    r.played = std::array::from_fn(|p| g.played[at(p)]);
    r.left = std::array::from_fn(|p| g.left[at(p)]);
    r.recent = std::array::from_fn(|p| g.recent[at(p)]);
    r.order = g.order.map(seat);
    r.current = seat(g.current);
    r.last_player = seat(g.last_player);
    r.declarer = g.declarer ^ (me as u8 & 1);
    r
}

/// Whether this decision suits a drill, before asking the network.
fn suits(kind: &str, g: &Hand, moves: &[Move]) -> bool {
    let me = g.current as usize;
    let normal = moves.iter().any(|m| m.kind != PASS && m.tier() == 0);
    let bomb = moves.iter().any(|m| m.tier() > 0);
    let enemy = g.last.is_some() && (g.last_player as usize ^ me) & 1 == 1;
    let plain = g.last.as_ref().is_some_and(|m| m.tier() == 0);
    let foes = [(me + 1) % 4, (me + 3) % 4].map(|p| g.left[p]);
    let small = foes.iter().any(|&n| (1..=2).contains(&n));
    let total: u8 = g.left.iter().sum();
    if g.left[me] < 3 || moves.iter().any(|m| m.len == g.left[me]) {
        return false;
    }
    match kind {
        "lead" => g.last.is_none() && g.left[me] >= 10 && !small,
        "beat" => enemy && plain && normal && !small,
        "bomb" => enemy && plain && !normal && bomb,
        "danger" => small && (normal || bomb) && moves.len() > 2,
        "endgame" => total <= 24 && moves.len() > 2,
        "partner" => g.last.is_some() && !enemy && normal && g.left[me] > 3,
        _ => false,
    }
}

/// Play hands until the asked-for kind of decision comes up with a clear answer.
fn drill(net: &PolicyNet, kind: &str, rng: &mut Rng) -> Res<Value> {
    // Fix whether the answer is to pass before looking, so that passing is not always right (or wrong).
    let want_pass = rng.below(2) == 0;
    let mut moves = vec![];
    for game in 0..60 {
        let mut g = Hand::deal(rng, false);
        loop {
            settle(&mut g, &mut moves);
            if g.done {
                break;
            }
            let p = odds(net, &g, &moves);
            let best = choose(&p, 0.0, 0.0, rng);
            let either = g.last.is_none() || game >= 40 || kind == "danger" || kind == "endgame";
            if suits(kind, &g, &moves) && p[best] > 0.7 && (either || (moves[best].kind == PASS) == want_pass) && rng.below(3) == 0 {
                return Ok(hand_json(&rotate(&g, g.current as usize)));
            }
            g.step(&moves[choose(&p.iter().map(|x| x.ln()).collect::<Vec<_>>(), 1.0, 0.0, rng)]);
        }
    }
    Err("no such spot found, try again".into())
}

// ---- Commands ----

fn run(app: &mut App, v: &Value) -> Res<Value> {
    let cmd = text(v, "cmd")?;
    let mut rng = Rng::new(v["seed"].as_u64().unwrap_or(1));
    if cmd == "deal" {
        // The tribute depends on the last finishing order. `back` is the card seat 0 returns, if it receives one.
        let level = num(v, "level")? as u8 % 13;
        let mut g = Hand::deal(&mut rng, false);
        let mut tributes = vec![];
        let mut leader = v["leader"].as_u64().map_or(g.current, |x| x as u8 % 4);
        let (mut options, before) = (vec![], g.hands);
        let order = bytes(&v["order"]);
        if order.len() == 4 {
            let order: [u8; 4] = order.try_into().unwrap();
            let back = v["back"].as_u64().map(|x| x as u8);
            let seen = RefCell::new(vec![]);
            (leader, tributes) = exchange_tribute_with(&mut g.hands, &order, level, &mut g.known, |r, hand| {
                let can = return_options(hand, level);
                let pick = back.filter(|b| r == 0 && can.contains(b));
                if r == 0 {
                    *seen.borrow_mut() = can;
                }
                pick
            });
            options = seen.into_inner();
        }
        let g = Hand::new(g.hands, level, leader, g.known, leader & 1);
        let t: Vec<Value> = tributes
            .iter()
            .map(|t| json!({"giver": t.giver, "receiver": t.receiver, "paid": t.paid, "back": t.back}))
            .collect();
        return Ok(json!({"pos": hand_json(&g), "tributes": t, "options": options, "before": before.each_ref().map(cards_of)}));
    }
    if cmd == "drill" {
        let net = app.nets.get(text(v, "net")?).ok_or("network not loaded")?;
        return drill(net, text(v, "kind")?, &mut rng);
    }
    if cmd == "set" {
        let mut g = hand_from(&v["pos"])?;
        for m in v["log"].as_array().into_iter().flatten() {
            play(&mut g, &move_from(m)?)?;
        }
        let out = hand_json(&g);
        app.game = Some(g);
        return Ok(out);
    }
    let g = app.game.as_mut().ok_or("no game")?;
    let net = || app.nets.get(text(v, "net")?).ok_or_else(|| "network not loaded".to_string());
    match cmd {
        "read" => {
            let cards = bytes(&v["cards"]);
            let list = interpret(&cards, g.level);
            Ok(list
                .iter()
                .map(|m| {
                    let mut x = move_json(m);
                    x["ok"] = json!(beats(m, g.last.as_ref()));
                    x
                })
                .collect())
        }
        "play" => {
            play(g, &move_from(&v["move"])?)?;
            Ok(hand_json(g))
        }
        "bot" => {
            let moves = legal(g);
            let p: Vec<f32> = odds(net()?, g, &moves).iter().map(|x| x.ln()).collect();
            let m = moves[choose(&p, v["tau"].as_f64().unwrap_or(0.0) as f32, 0.0, &mut rng)];
            g.step(&m);
            Ok(json!({"move": move_json(&m), "pos": hand_json(g)}))
        }
        "advise" => {
            let extra = if v["move"].is_object() { Some(move_from(&v["move"])?) } else { None };
            if let Some(m) = &extra {
                check_legal(g, m)?;
            }
            Ok(advise(net()?, g, extra))
        }
        "arrange" => {
            let hand = &g.hands[v["seat"].as_u64().unwrap_or(0) as usize % 4];
            let (plays, bombs) = plan::plan(hand, g.level);
            let groups: Vec<Value> = arrange(hand, g.level).iter().map(move_json).collect();
            Ok(json!({"groups": groups, "plays": plays, "bombs": bombs}))
        }
        "par" => {
            // What this deal is worth to seat 0's team when the network plays every seat.
            let mut hands = vec![g.clone(); num(v, "n")? as usize];
            let seats = Seats { nets: Nets { policy: net()?, value: None }, opponent: None };
            let values = rollout(seats, &mut hands, u32::MAX, ROLLOUT_TAU, &mut rng);
            Ok(json!(values.iter().map(|x| (x * 3.0).round()).collect::<Vec<f32>>()))
        }
        "check" => {
            // Try each move in the same sampled deals of the unseen cards, played out by the network.
            let list = v["moves"].as_array().ok_or("missing moves")?.iter().map(move_from).collect::<Res<Vec<Move>>>()?;
            for m in &list {
                check_legal(g, m)?;
            }
            let (me, n) = (g.current as usize, num(v, "worlds")? as usize);
            let mut branches = vec![];
            for _ in 0..n {
                let mut world = g.clone();
                world.resample_hidden(me, &mut rng);
                for m in &list {
                    let mut next = world.clone();
                    next.step(m);
                    branches.push(next);
                }
            }
            let seats = Seats { nets: Nets { policy: net()?, value: None }, opponent: None };
            let sign = if me & 1 == 0 { 3.0 } else { -3.0 };
            let values = rollout(seats, &mut branches, u32::MAX, ROLLOUT_TAU, &mut rng);
            let rows: Vec<Vec<f32>> = values.chunks(list.len()).map(|w| w.iter().map(|x| (x * sign).round()).collect()).collect();
            Ok(json!(rows))
        }
        _ => Err(format!("unknown command {cmd}")),
    }
}

pub fn command(input: &[u8]) -> Vec<u8> {
    let out = serde_json::from_slice(input)
        .map_err(|e| e.to_string())
        .and_then(|v: Value| APP.with_borrow_mut(|app| run(app, &v)));
    match out {
        Ok(v) => json!({"ok": v}),
        Err(e) => json!({"error": e}),
    }
    .to_string()
    .into_bytes()
}

pub fn add_net(name: &str, data: &[u8]) -> Res<()> {
    let net = read_net(data)?;
    APP.with_borrow_mut(|app| app.nets.insert(name.into(), net));
    Ok(())
}

// ---- Memory interface for JavaScript: every buffer starts with its u32 length ----

fn hand_over(data: Vec<u8>) -> *mut u8 {
    let mut out = Vec::with_capacity(data.len() + 4);
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    Box::into_raw(out.into_boxed_slice()) as *mut u8
}

#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; n].into_boxed_slice()) as *mut u8
}

/// # Safety
/// `ptr` and `n` must come from `alloc`, or be a returned buffer and its length plus 4.
#[no_mangle]
pub unsafe extern "C" fn release(ptr: *mut u8, n: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)));
}

/// # Safety
/// `ptr..ptr + n` must be readable.
#[no_mangle]
pub unsafe extern "C" fn call(ptr: *const u8, n: usize) -> *mut u8 {
    hand_over(command(std::slice::from_raw_parts(ptr, n)))
}

/// # Safety
/// Both ranges must be readable.
#[no_mangle]
pub unsafe extern "C" fn load(name: *const u8, n: usize, data: *const u8, size: usize) -> *mut u8 {
    let name = String::from_utf8_lossy(std::slice::from_raw_parts(name, n)).into_owned();
    let out = match add_net(&name, std::slice::from_raw_parts(data, size)) {
        Ok(()) => json!({"ok": true}),
        Err(e) => json!({"error": e}),
    };
    hand_over(out.to_string().into_bytes())
}
