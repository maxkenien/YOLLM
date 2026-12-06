use std::cmp::Ordering::Greater;

use rand::{random, random_range};

use crate::config::{HIDDEN_SIZE, INOUT_SIZE};

mod math;
mod config;

#[derive(Clone, Copy)]
struct Neuron {
    id: u32,
    bias: f32,
    threshold: f32,
    energy: f32,
}

#[derive(Clone, Copy)]
struct Weight {
    id: u32,
    weight: f32,
    threshold: f32,
}

struct DualIDWithData {
    n1: u32,
    n2: u32,
    data: u32
}

#[derive(Clone, Copy)]
enum UF {
    U32(u32),
    F32(f32)
}

struct NN {
    input: Vec<Neuron>,
    hidden: Vec<Neuron>,
    output: Vec<Neuron>,
    weights: Vec<Weight>,
    lovers: Vec<DualIDWithData>,
    owners: Vec<DualIDWithData>,
    reward_grad: f32,
    enthaein: f32,
    queue: Vec<[UF;2]>,
}

impl Weight {
    fn new(id: &u32) -> Self {
        Weight { id: id.clone(), weight: random_range(-1.0..=1.0), threshold: random_range(-0.9..=0.9)}
    }
}

impl NN {
    fn new() -> Self {
        let mut owners: Vec<DualIDWithData> = Vec::new();

        let mut weight_count = 1u32;
        let mut neuron_count = 1u32;

        let total_neurons = INOUT_SIZE[0] + INOUT_SIZE[1] + HIDDEN_SIZE;

        let mut weights: Vec<Weight> = Vec::new();
        for x in 1..=total_neurons {
            for _ in 1..=5 {
                weights.push(Weight::new(&weight_count));
                owners.push(DualIDWithData {
                    n1: x,
                    n2: {let generation = random_range((x as i32 -20)..=(x as i32+20));
                         if generation < 1 {1u32} else if generation > total_neurons as i32 {total_neurons} else {generation as u32}},
                    data: weight_count,
                });
                weight_count += 1;
            }
        }

        let mut input_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::INOUT_SIZE[0] {
            input_neurons.push({
                Neuron { id: neuron_count, bias: random_range(-1.0..=1.0), threshold: random_range(-0.9..=0.9), energy: 0.0 }
            });
            neuron_count += 1;
        }

        let mut hidden_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::HIDDEN_SIZE {
            hidden_neurons.push({
                Neuron { id: neuron_count, bias: random_range(-1.0..=1.0), threshold: random_range(-0.9..=0.9), energy: 0.0 }
            });
            neuron_count += 1;
        }

        let mut output_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::INOUT_SIZE[1] {
            output_neurons.push({
                Neuron { id: neuron_count, bias: random_range(-1.0..=1.0), threshold: random_range(-0.9..=0.9), energy: 0.0 }
            });
            neuron_count += 1;
        }

        NN {
            input: input_neurons,
            hidden: hidden_neurons,
            output: output_neurons,
            weights: weights,
            lovers: Vec::new(),
            owners: owners,
            reward_grad: 0.0,
            enthaein: 0.0,
            queue: Vec::new(),
        }
    }
}

fn main() {
    let mut test = NN::new();
    println!("{:?}", test.tick([random(); config::INOUT_SIZE[0] as usize]));
}
