//! CPU inference for the policy (Q) and value networks. Inputs are sparse; hidden layers use `gemm`.

use crate::features::{self, Sparse};
use crate::hand::Hand;
use std::collections::HashMap;

pub type Weights = HashMap<String, (Vec<usize>, Vec<f32>)>;

struct Dense {
    inputs: usize,
    outputs: usize,
    w: Vec<f32>, // row-major, one row per input
    b: Vec<f32>,
}

impl Dense {
    fn load(weights: &Weights, name: &str) -> Result<Self, String> {
        let get = |n: String| weights.get(&n).ok_or(format!("missing weight {n}"));
        let (shape, torch) = get(format!("{name}.weight"))?;
        let b = get(format!("{name}.bias"))?.1.clone();
        if shape.len() != 2 || torch.len() != shape[0] * shape[1] || b.len() != shape[0] {
            return Err(format!("bad shape for {name}"));
        }
        let (outputs, inputs) = (shape[0], shape[1]);
        let mut w = vec![0.0; inputs * outputs];
        for o in 0..outputs {
            for i in 0..inputs {
                w[i * outputs + o] = torch[o * inputs + i];
            }
        }
        Ok(Dense { inputs, outputs, w, b })
    }

    #[inline]
    fn add_sparse(&self, row: &[(u16, f32)], out: &mut [f32]) {
        for &(i, v) in row {
            let w = &self.w[i as usize * self.outputs..][..self.outputs];
            for (o, &x) in out[..self.outputs].iter_mut().zip(w) {
                *o += v * x;
            }
        }
    }

    fn sparse(&self, x: &Sparse, out: &mut Vec<f32>) {
        out.clear();
        for i in 0..x.len() {
            out.extend_from_slice(&self.b);
            let at = i * self.outputs;
            self.add_sparse(x.row(i), &mut out[at..]);
        }
    }

    fn dense(&self, x: &[f32], out: &mut Vec<f32>) {
        let n = x.len() / self.inputs;
        out.clear();
        for _ in 0..n {
            out.extend_from_slice(&self.b);
        }
        if n == 0 {
            return;
        }
        // SAFETY: strides and sizes describe exactly the slices above.
        unsafe {
            gemm::gemm(
                n, self.outputs, self.inputs,
                out.as_mut_ptr(), 1, self.outputs as isize, true,
                x.as_ptr(), 1, self.inputs as isize,
                self.w.as_ptr(), 1, self.outputs as isize,
                1.0, 1.0, false, false, false, gemm::Parallelism::None,
            );
        }
    }
}

fn relu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = v.max(0.0));
}

fn load_seq(weights: &Weights, name: &str) -> Result<Vec<Dense>, String> {
    let mut ids: Vec<usize> = weights
        .keys()
        .filter_map(|k| k.strip_prefix(name)?.strip_prefix('.')?.strip_suffix(".weight")?.parse().ok())
        .collect();
    ids.sort();
    if ids.is_empty() {
        return Err(format!("no layers named {name}"));
    }
    ids.iter().map(|i| Dense::load(weights, &format!("{name}.{i}"))).collect()
}

#[derive(Default)]
struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
}

fn run_seq(layers: &[Dense], x: &mut Scratch) {
    for l in layers {
        relu(&mut x.a);
        l.dense(&x.a, &mut x.b);
        std::mem::swap(&mut x.a, &mut x.b);
    }
}

/// Q(state, action) with a shared state encoding.
pub struct PolicyNet {
    state: Vec<Dense>,
    action: Dense,
    head: Vec<Dense>,
    concat: bool,
}

/// Inputs for a batch of decisions; `sizes[i]` actions belong to state `i`.
#[derive(Default)]
pub struct Batch {
    pub states: Sparse,
    pub bases: Sparse,
    pub deltas: Sparse,
    pub sizes: Vec<usize>,
}

impl Batch {
    pub fn clear(&mut self) {
        self.states.clear();
        self.bases.clear();
        self.deltas.clear();
        self.sizes.clear();
    }
}

impl PolicyNet {
    pub fn load(weights: &Weights) -> Result<Self, String> {
        let (state, action, head) =
            (load_seq(weights, "state_net")?, Dense::load(weights, "action_net")?, load_seq(weights, "head")?);
        let (s, h) = (state.last().unwrap().outputs, head[0].inputs);
        let concat = h == s + action.outputs;
        if !concat && (h != s || h != action.outputs) {
            return Err("layer sizes do not fit together".into());
        }
        if state[0].inputs != features::STATE_DIM || ![false, true].map(features::action_dim).contains(&action.inputs) {
            return Err("network inputs do not match this engine".into());
        }
        Ok(PolicyNet { state, action, head, concat })
    }

    /// Whether actions carry the plan columns.
    pub fn plans(&self) -> bool {
        self.action.inputs == features::action_dim(true)
    }

    /// One value per action, in order.
    pub fn forward(&self, x: &Batch) -> Vec<f32> {
        let mut s = Scratch::default();
        self.state[0].sparse(&x.states, &mut s.a);
        run_seq(&self.state[1..], &mut s);
        let (width, n) = (self.action.outputs, self.head[0].inputs);
        let mut merged = Vec::with_capacity(x.deltas.len() * n);
        let (mut a, mut start) = (0, vec![0.0; n]);
        for (i, &size) in x.sizes.iter().enumerate() {
            let encoded = &s.a[i * (s.a.len() / x.sizes.len())..][..n - if self.concat { width } else { 0 }];
            start[..encoded.len()].copy_from_slice(encoded);
            let at = if self.concat { encoded.len() } else { 0 };
            if self.concat {
                start[at..].fill(0.0);
            }
            for (o, &b) in start[at..].iter_mut().zip(&self.action.b) {
                *o += b;
            }
            self.action.add_sparse(x.bases.row(i), &mut start[at..]);
            for _ in 0..size {
                let row = merged.len();
                merged.extend_from_slice(&start);
                self.action.add_sparse(x.deltas.row(a), &mut merged[row + at..]);
                a += 1;
            }
        }
        let mut h = Scratch { a: merged, b: s.b };
        run_seq(&self.head, &mut h);
        h.a
    }
}

/// Value of a fully visible state for the team to act.
pub struct ValueNet(Vec<Dense>);

impl ValueNet {
    pub fn load(weights: &Weights) -> Result<Self, String> {
        let net = load_seq(weights, "net")?;
        if ![features::FULL_DIM, features::FULL_PLAN_DIM].contains(&net[0].inputs) {
            return Err("value network inputs do not match this engine".into());
        }
        Ok(ValueNet(net))
    }
    pub fn inputs(&self) -> usize {
        self.0[0].inputs
    }
    /// Append the row this network expects. `learner`: the team to act is being trained against a fixed opponent.
    pub fn encode(&self, g: &Hand, learner: bool, out: &mut Sparse) {
        features::full_state(g, (self.inputs() == features::FULL_PLAN_DIM).then_some(learner), out);
    }
    pub fn forward(&self, x: &Sparse) -> Vec<f32> {
        let mut s = Scratch::default();
        self.0[0].sparse(x, &mut s.a);
        run_seq(&self.0[1..], &mut s);
        s.a
    }
}
