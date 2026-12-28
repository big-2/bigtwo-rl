//! Python bindings.

mod endgame;
mod features;
mod hand;
mod moves;
mod net;
mod plan;
mod sim;
mod study;

use hand::{Hand, Rng};
use moves::{Move, TYPES};
use net::{PolicyNet, ValueNet, Weights};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sim::{Lookahead, Nets, Player, Samples, Seats, SelfPlay};

fn bad(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn weights(d: &Bound<PyDict>) -> PyResult<Weights> {
    let mut out = Weights::new();
    for (k, v) in d.iter() {
        let a: PyReadonlyArrayDyn<f32> = v.extract().map_err(|_| bad("weights must be float32 arrays"))?;
        out.insert(k.extract()?, (a.shape().to_vec(), a.as_slice().map_err(bad)?.to_vec()));
    }
    Ok(out)
}

/// Policy network plus an optional value network, loaded from PyTorch state dicts.
#[pyclass(name = "Nets", frozen)]
struct PyNets {
    policy: PolicyNet,
    value: Option<ValueNet>,
}

#[pymethods]
impl PyNets {
    #[new]
    #[pyo3(signature = (policy, value=None))]
    fn new(policy: &Bound<PyDict>, value: Option<&Bound<PyDict>>) -> PyResult<Self> {
        let value = value.map(|v| ValueNet::load(&weights(v)?).map_err(bad)).transpose()?;
        Ok(PyNets { policy: PolicyNet::load(&weights(policy)?).map_err(bad)?, value })
    }
}

impl PyNets {
    fn view(&self) -> Nets<'_> {
        Nets { policy: &self.policy, value: self.value.as_ref() }
    }
}

fn counts(x: &PyReadonlyArray2<u8>) -> PyResult<[moves::Counts; 4]> {
    if x.shape() != [4, TYPES] {
        return Err(bad("expected a (4, 54) uint8 array"));
    }
    Ok(sim::counts_from(x.as_slice().map_err(bad)?))
}

/// One hand, for tests and inspection.
#[pyclass(name = "Hand")]
struct PyHand(Hand, Vec<Move>);

#[pymethods]
impl PyHand {
    #[new]
    fn new(hands: PyReadonlyArray2<u8>, level: u8, leader: u8, known: PyReadonlyArray2<u8>, declarer: u8) -> PyResult<Self> {
        if level > 12 || leader > 3 || declarer > 1 {
            return Err(bad("level, leader or declarer out of range"));
        }
        let mut h = PyHand(Hand::new(counts(&hands)?, level, leader, counts(&known)?, declarer), vec![]);
        h.0.legal(&mut h.1);
        Ok(h)
    }
    /// Legal moves as (kind, key, cards).
    fn legal(&self) -> Vec<(u8, u8, Vec<u32>)> {
        self.1.iter().map(|m| (m.kind, m.key, m.cards().iter().map(|&c| c as u32).collect())).collect()
    }
    fn step(&mut self, choice: usize) -> PyResult<()> {
        let m = *self.1.get(choice).ok_or(bad("no such move"))?;
        self.0.step(&m);
        self.1.clear();
        if !self.0.done {
            self.0.legal(&mut self.1);
        }
        Ok(())
    }
    #[getter]
    fn done(&self) -> bool {
        self.0.done
    }
    #[getter]
    fn current_player(&self) -> u8 {
        self.0.current
    }
    /// Levels won by team 0, once done.
    fn margin(&self) -> PyResult<i32> {
        if self.0.done { Ok(self.0.margin()) } else { Err(bad("hand is not finished")) }
    }
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        let (mut s, mut out) = (Default::default(), vec![]);
        features::state(&self.0, &mut s);
        features::dense(s.row(0), features::STATE_DIM, &mut out);
        PyArray1::from_vec(py, out)
    }
    #[pyo3(signature = (plans=false, learner=false))]
    fn full_state<'py>(&self, py: Python<'py>, plans: bool, learner: bool) -> Bound<'py, PyArray1<u8>> {
        let (mut s, mut out) = (Default::default(), vec![]);
        features::full_state(&self.0, plans.then_some(learner), &mut s);
        features::dense(s.row(0), if plans { features::FULL_PLAN_DIM } else { features::FULL_DIM }, &mut out);
        PyArray1::from_vec(py, out)
    }
    #[pyo3(signature = (plans=false))]
    fn actions<'py>(&self, py: Python<'py>, plans: bool) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let mut out = vec![];
        self.1.iter().for_each(|m| features::action_dense(&self.0, m, plans, &mut out));
        PyArray1::from_vec(py, out).reshape([self.1.len(), features::action_dim(plans)])
    }
    /// Q-value of each legal move.
    fn q(&self, nets: &PyNets) -> Vec<f32> {
        let mut b = net::Batch::default();
        features::state(&self.0, &mut b.states);
        let mut n = [0; 16];
        features::action_base(&self.0, &mut n, &mut b.bases);
        self.1.iter().for_each(|m| features::action_delta(&self.0, &n, m, nets.policy.plans(), &mut b.deltas));
        b.sizes.push(self.1.len());
        nets.policy.forward(&b)
    }
    fn value(&self, nets: &PyNets) -> PyResult<f32> {
        let mut s = Default::default();
        let value = nets.value.as_ref().ok_or(bad("no value network"))?;
        value.encode(&self.0, false, &mut s);
        Ok(value.forward(&s)[0])
    }
    /// The four hands after redealing what `viewer` cannot see.
    fn resampled<'py>(&self, py: Python<'py>, viewer: usize, seed: u64) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let mut h = self.0.clone();
        h.resample_hidden(viewer, &mut Rng::new(seed));
        PyArray1::from_vec(py, h.hands.concat()).reshape([4, TYPES])
    }
}

/// Deal a hand as the engine does: (hands, level, leader, known).
#[pyfunction]
fn deal<'py>(py: Python<'py>, seed: u64, tribute: bool) -> PyResult<(Bound<'py, PyArray2<u8>>, u8, u8, Bound<'py, PyArray2<u8>>)> {
    let h = Hand::deal(&mut Rng::new(seed), tribute);
    let grid = |x: [moves::Counts; 4]| PyArray1::from_vec(py, x.concat()).reshape([4, TYPES]);
    Ok((grid(h.hands)?, h.level, h.current, grid(h.known)?))
}

/// Exchange tribute in place for a given finishing order: (hands, leader, known).
#[pyfunction]
fn tribute<'py>(
    py: Python<'py>, hands: PyReadonlyArray2<u8>, order: [u8; 4], level: u8,
) -> PyResult<(Bound<'py, PyArray2<u8>>, u8, Bound<'py, PyArray2<u8>>)> {
    let (mut h, mut known) = (counts(&hands)?, [[0; TYPES]; 4]);
    let leader = hand::exchange_tribute(&mut h, &order, level, &mut known);
    let grid = |x: [moves::Counts; 4]| PyArray1::from_vec(py, x.concat()).reshape([4, TYPES]);
    Ok((grid(h)?, leader, grid(known)?))
}

/// Split `total` items into chunks and run them on `threads` threads; results keep chunk order.
fn parallel<T: Send>(total: usize, chunk: usize, threads: usize, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let jobs = total.div_ceil(chunk);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if j >= jobs {
                    return;
                }
                let r = f(j, chunk.min(total - j * chunk));
                done.lock().unwrap().push((j, r));
            });
        }
    });
    let mut out = done.into_inner().unwrap();
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn seeded(seed: u64, job: usize) -> Rng {
    Rng::new(seed.wrapping_mul(0xD1342543DE82EF95).wrapping_add(job as u64 + 1))
}

/// Self-play with look-ahead labels. `depth=None` plays every look-ahead to the end;
/// `repeats=0` skips look-ahead and returns only the network's own estimates `q`.
#[pyfunction]
#[pyo3(signature = (nets, games, seed, threads=4, chunk=128, top_k=4, extra=1, repeats=1, depth=None, label_prob=0.1,
                    value_prob=0.1, tau=0.0, look_tau=0.0, eps=0.0, tribute=0.5, opponent=None))]
#[allow(clippy::too_many_arguments)]
fn self_play<'py>(
    py: Python<'py>, nets: &PyNets, games: usize, seed: u64, threads: usize, chunk: usize, top_k: usize, extra: usize,
    repeats: usize, depth: Option<u32>, label_prob: f32, value_prob: f32, tau: f32, look_tau: f32, eps: f32, tribute: f32,
    opponent: Option<&PyNets>,
) -> PyResult<Bound<'py, PyDict>> {
    if chunk == 0 {
        return Err(bad("chunk must be positive"));
    }
    let look = Lookahead { top_k, depth: depth.unwrap_or(u32::MAX), repeats, tau: look_tau, prior: 0.0 };
    let seats = Seats { nets: nets.view(), opponent: opponent.map(|o| &o.policy) };
    let opts = SelfPlay { look, extra, label_prob, value_prob, tau, eps, tribute };
    let parts = py.detach(|| {
        parallel(games, chunk, threads, |j, n| sim::self_play(seats, n, opts, &mut seeded(seed, j)))
    });
    let mut all = Samples::default();
    for mut p in parts {
        let offset = (all.states.len() / features::STATE_DIM) as i64;
        all.index.extend(p.index.iter().map(|i| i + offset));
        all.states.append(&mut p.states);
        all.actions.append(&mut p.actions);
        all.targets.append(&mut p.targets);
        all.q.append(&mut p.q);
        all.full.append(&mut p.full);
        all.outcomes.append(&mut p.outcomes);
        all.margins.append(&mut p.margins);
        all.decisions += p.decisions;
    }
    let grid = |x: Vec<u8>, w: usize| { let n = x.len() / w; PyArray1::from_vec(py, x).reshape([n, w]) };
    let d = PyDict::new(py);
    d.set_item("states", grid(all.states, features::STATE_DIM)?)?;
    d.set_item("actions", grid(all.actions, features::action_dim(nets.policy.plans()))?)?;
    d.set_item("index", PyArray1::from_vec(py, all.index))?;
    d.set_item("targets", PyArray1::from_vec(py, all.targets))?;
    d.set_item("q", PyArray1::from_vec(py, all.q))?;
    d.set_item("full", grid(all.full, nets.value.as_ref().map_or(features::FULL_DIM, |v| v.inputs()))?)?;
    d.set_item("outcomes", PyArray1::from_vec(py, all.outcomes))?;
    d.set_item("margins", PyArray1::from_vec(py, all.margins))?;
    d.set_item("decisions", all.decisions)?;
    Ok(d)
}

type SearchArgs = (usize, usize, Option<u32>, f32, f32); // (candidates, worlds, depth, temperature, prior weight)

fn player(nets: &PyNets, search: Option<SearchArgs>, tau: f32) -> PyResult<Player<'_>> {
    if search.is_some_and(|s| s.0 == 0 || s.1 == 0) {
        return Err(bad("search needs at least one candidate and one world"));
    }
    let look = |(top_k, repeats, depth, tau, prior): SearchArgs| {
        Lookahead { top_k, repeats, depth: depth.unwrap_or(u32::MAX), tau, prior }
    };
    Ok(Player { nets: nets.view(), search: search.map(look), tau })
}

/// Play every deal twice with teams swapped. Returns levels won by `a`, shape (deals, 2).
#[pyfunction]
#[pyo3(signature = (a, b, deals, seed, threads=4, search_a=None, search_b=None, tribute=0.0, chunk=64,
                    tau_a=0.0, tau_b=0.0))]
#[allow(clippy::too_many_arguments)]
fn evaluate<'py>(
    py: Python<'py>, a: &PyNets, b: &PyNets, deals: usize, seed: u64, threads: usize,
    search_a: Option<SearchArgs>, search_b: Option<SearchArgs>, tribute: f32, chunk: usize,
    tau_a: f32, tau_b: f32,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let (pa, pb) = (player(a, search_a, tau_a)?, player(b, search_b, tau_b)?);
    let parts = py.detach(|| {
        parallel(deals, chunk.max(1), threads, |j, n| {
            let mut rng = seeded(seed, j);
            let mut one: Vec<Hand> = (0..n).map(|_| { let t = rng.unit() < tribute; Hand::deal(&mut rng, t) }).collect();
            let mut two = one.clone();
            let x = sim::play([pa, pb], &mut one, &mut rng);
            let y = sim::play([pb, pa], &mut two, &mut rng);
            x.into_iter().zip(y).flat_map(|(x, y)| [x, -y]).collect::<Vec<i32>>()
        })
    });
    let all = parts.concat();
    PyArray1::from_vec(py, all).reshape([deals, 2])
}

/// Fewest (plays, bombs) that empty a hand, minimising plays - bombs.
#[pyfunction(name = "plan")]
fn plan_hand(hand: PyReadonlyArray1<u8>, level: u8) -> PyResult<(u8, u8)> {
    let hand: moves::Counts = hand.as_slice().map_err(bad)?.try_into().map_err(|_| bad("expected 54 card counts"))?;
    if level > 12 {
        return Err(bad("level out of range"));
    }
    Ok(plan::plan(&hand, level))
}

/// Log sampled self-play decisions and how each option turns out in the same deal. See `study.rs`.
#[pyfunction]
#[pyo3(signature = (nets, games, seed, threads=4, chunk=64, label_prob=0.1, top=3, random=1, tau=0.0, tribute=0.5))]
#[allow(clippy::too_many_arguments)]
fn study_play<'py>(
    py: Python<'py>, nets: &PyNets, games: usize, seed: u64, threads: usize, chunk: usize, label_prob: f32, top: usize,
    random: usize, tau: f32, tribute: f32,
) -> PyResult<Bound<'py, PyDict>> {
    let (chunk, opts) = (chunk.max(1), study::StudyOptions { label_prob, top, random, tau, tribute });
    let parts = py.detach(|| {
        parallel(games, chunk, threads, |j, n| {
            study::study(nets.view(), n, (j * chunk) as u32, opts, &mut seeded(seed, j))
        })
    });
    let mut all = study::Study::default();
    for mut p in parts {
        let offset = all.hand_id.len() as u32;
        all.index.extend(p.index.iter().map(|i| i + offset));
        all.decisions.append(&mut p.decisions);
        all.hand_id.append(&mut p.hand_id);
        all.result.append(&mut p.result);
        all.moves.append(&mut p.moves);
        all.prob.append(&mut p.prob);
        all.share.append(&mut p.share);
        all.deals.append(&mut p.deals);
        all.margins.append(&mut p.margins);
    }
    let d = PyDict::new(py);
    let (n, m) = (all.hand_id.len(), all.index.len());
    d.set_item("decisions", PyArray1::from_vec(py, all.decisions).reshape([n, study::DECISION_DIM])?)?;
    d.set_item("hand_id", PyArray1::from_vec(py, all.hand_id))?;
    d.set_item("result", PyArray1::from_vec(py, all.result))?;
    d.set_item("index", PyArray1::from_vec(py, all.index))?;
    d.set_item("moves", PyArray1::from_vec(py, all.moves).reshape([m, study::MOVE_META.len()])?)?;
    d.set_item("prob", PyArray1::from_vec(py, all.prob))?;
    d.set_item("share", PyArray1::from_vec(py, all.share))?;
    d.set_item("deals", PyArray1::from_vec(py, all.deals).reshape([games, 4 * TYPES + 7])?)?;
    d.set_item("margins", PyArray1::from_vec(py, all.margins))?;
    Ok(d)
}

/// A small endgame solved exactly. Built from remaining cards that everybody knows, but not who holds them.
#[pyclass(name = "Endgame")]
struct PyEndgame {
    game: endgame::Endgame,
    strategy: Vec<f64>,
    proof: Option<endgame::Certificate>,
    rounds: usize,
}

type MoveRow = (u8, u8, Vec<u32>, f64, f64, f64); // kind, key, cards, equilibrium share, value, network share

#[pymethods]
impl PyEndgame {
    /// `hand` supplies the public state; who holds what in it is ignored.
    #[new]
    #[pyo3(signature = (hand, max_nodes=1_000_000))]
    fn new(hand: &PyHand, max_nodes: usize) -> PyResult<Self> {
        let game = endgame::Endgame::new(&hand.0, max_nodes)
            .ok_or(bad("the hand is over, a hand is too big, a straight flush is possible, or the tree is too large"))?;
        Ok(PyEndgame { game, strategy: vec![], proof: None, rounds: 0 })
    }
    /// Solve and return (value for team 0, best gain of each player, floor, ceiling).
    #[pyo3(signature = (rounds=2000, target=0.001))]
    fn solve(&mut self, py: Python, rounds: usize, target: f64) -> (f64, [f64; 4], f64, f64) {
        let (strategy, proof, rounds) = py.detach(|| self.game.solve(rounds.max(1), target));
        (self.strategy, self.proof, self.rounds) = (strategy, Some(proof), rounds);
        (proof.value, proof.gains, proof.floor, proof.ceiling)
    }
    /// The same numbers for the network's own play.
    #[pyo3(signature = (nets, tau=0.0))]
    fn check(&self, nets: &PyNets, tau: f32) -> (f64, [f64; 4], f64, f64) {
        let proof = self.game.check(&self.game.network(nets.view(), tau));
        (proof.value, proof.gains, proof.floor, proof.ceiling)
    }
    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        (self.game.deals(), self.game.nodes(), self.game.views.len())
    }
    /// For each hand the player to act may hold: (probability, own cards, moves).
    #[pyo3(signature = (nets=None))]
    fn advice(&self, nets: Option<&PyNets>) -> PyResult<Vec<(f64, Vec<u32>, Vec<MoveRow>)>> {
        if self.strategy.is_empty() {
            return Err(bad("solve first"));
        }
        let values = self.game.move_values(&self.strategy);
        let network = nets.map(|n| self.game.network(n.view(), 0.0));
        Ok(self.game.roots().into_iter().map(|(set, chance)| {
            let v = &self.game.views[set as usize];
            let own = &v.hand.hands[v.hand.current as usize];
            let cards = (0..TYPES as u32).flat_map(|c| std::iter::repeat_n(c, own[c as usize] as usize)).collect();
            let moves = v.moves.iter().enumerate().map(|(a, m)| {
                let i = v.offset + a;
                let cards = m.cards().iter().map(|&c| c as u32).collect();
                (m.kind, m.key, cards, self.strategy[i], values[i], network.as_ref().map_or(0.0, |n| n[i]))
            }).collect();
            (chance, cards, moves)
        }).collect())
    }
}

/// Solve endgames that come up in self-play. With `beliefs`, deals are weighted by how well they explain the play
/// so far (exact, as the policy that produced it is known); otherwise all deals are equally likely.
/// Returns certificates of the equilibrium, of the
/// equilibrium without mixing and of each network, plus one
/// row per hand and move at the first decision.
#[pyfunction]
#[pyo3(signature = (nets, games, seed, threads=4, max_total=12, max_nodes=300_000, rounds=1000, target=0.002, chunk=16, others=vec![],
    beliefs=true))]
#[allow(clippy::too_many_arguments)]
fn solve_endgames<'py>(
    py: Python<'py>, nets: &PyNets, games: usize, seed: u64, threads: usize, max_total: u8, max_nodes: usize,
    rounds: usize, target: f64, chunk: usize, others: Vec<PyRef<'py, PyNets>>, beliefs: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let players: Vec<Nets> = std::iter::once(nets.view()).chain(others.iter().map(|n| n.view())).collect();
    let width = 8 + players.len();
    let parts = py.detach(|| {
        parallel(games, chunk.max(1), threads, |j, n| {
            let mut out = (vec![], vec![], vec![], vec![], vec![], 0usize, vec![]);
            for record in endgame::collect(players[0], n, &mut seeded(seed, j)) {
                // Play on until the tree is small enough.
                let found = endgame::spots(&record, max_total)
                    .find_map(|t| Some((t, endgame::Endgame::new(&record[t].0, max_nodes)?)));
                let Some((t, mut game)) = found else {
                    out.5 += 1;
                    continue;
                };
                let g = &record[t].0;
                if beliefs && game.reweigh(players[0], &record, t).is_none() {
                    out.5 += 1;
                    continue;
                }
                out.6.extend(<[f64; 2]>::from(game.calibration(g)));
                let (strategy, proof, used) = game.solve(rounds, target);
                let tables: Vec<Vec<f64>> = players.iter().map(|&p| game.network(p, 0.0)).collect();
                out.0.extend(proof.row());
                out.0.extend(game.check(&game.purified(&strategy)).row());
                tables.iter().for_each(|t| out.0.extend(game.check(t).row()));
                let last = g.last.unwrap_or(moves::PASS_MOVE);
                out.1.extend(g.hands.concat());
                out.1.extend([g.level, g.current, g.left[0], g.left[1], g.left[2], g.left[3], last.kind, last.key, last.len]);
                out.1.extend([g.last_player, g.finished, g.order[0], (used / 25).min(255) as u8]);
                out.2.extend([game.deals() as u32, game.nodes() as u32]);
                let values = game.move_values(&strategy);
                for (set, chance) in game.roots() {
                    let v = &game.views[set as usize];
                    let id = (out.0.len() / (7 * (players.len() + 2)) - 1) as f64;
                    for (a, m) in v.moves.iter().enumerate() {
                        let i = v.offset + a;
                        out.3.extend([id, set as f64, chance, m.kind as f64, m.key as f64, m.len as f64, strategy[i]]);
                        out.3.push(values[i]);
                        out.3.extend(tables.iter().map(|t| t[i]));
                        out.4.extend(v.hand.hands[v.hand.current as usize]);
                    }
                }
            }
            out
        })
    });
    let (mut proofs, mut spots, mut sizes, mut rows, mut own, mut skipped, mut calibration) =
        (vec![], vec![], vec![], vec![], vec![], 0, vec![]);
    for p in parts {
        let offset = (proofs.len() / (7 * (players.len() + 2))) as f64;
        rows.extend(p.3.chunks(width).flat_map(|r| std::iter::once(r[0] + offset).chain(r[1..].iter().copied())));
        proofs.extend(p.0);
        spots.extend(p.1);
        sizes.extend(p.2);
        own.extend(p.4);
        skipped += p.5;
        calibration.extend(p.6);
    }
    let d = PyDict::new(py);
    let (n, m) = (sizes.len() / 2, own.len() / TYPES);
    d.set_item("proofs", PyArray1::from_vec(py, proofs).reshape([n, players.len() + 2, 7])?)?;
    d.set_item("spots", PyArray1::from_vec(py, spots).reshape([n, 4 * TYPES + 13])?)?;
    d.set_item("sizes", PyArray1::from_vec(py, sizes).reshape([n, 2])?)?;
    d.set_item("rows", PyArray1::from_vec(py, rows).reshape([m, width])?)?;
    d.set_item("own", PyArray1::from_vec(py, own).reshape([m, TYPES])?)?;
    d.set_item("calibration", PyArray1::from_vec(py, calibration).reshape([n, 2])?)?;
    d.set_item("skipped", skipped)?;
    Ok(d)
}

#[pymodule]
fn guandan_engine(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyNets>()?;
    m.add_class::<PyHand>()?;
    m.add_class::<PyEndgame>()?;
    m.add_function(wrap_pyfunction!(solve_endgames, m)?)?;
    m.add_function(wrap_pyfunction!(deal, m)?)?;
    m.add_function(wrap_pyfunction!(tribute, m)?)?;
    m.add_function(wrap_pyfunction!(self_play, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(plan_hand, m)?)?;
    m.add_function(wrap_pyfunction!(study_play, m)?)?;
    m.add("DECISION_META", study::DECISION_META.to_vec())?;
    m.add("MOVE_META", study::MOVE_META.to_vec())?;
    m.add("FULL_DIM", features::FULL_DIM)?;
    m.add("FULL_PLAN_DIM", features::FULL_PLAN_DIM)?;
    m.add("PLAN_DIM", features::PLAN_DIM)?;
    Ok(())
}
