use rand::random_range;

use crate::config::{HIDDEN_SIZE, INOUT_SIZE};

mod config;
mod math;

//#[derive(Clone, Copy)]
struct Neuron {
    bias: f32,
    threshold: f32,
    energy: f32,
}

//#[derive(Clone, Copy)]
struct Weight {
    weight: f32,
    threshold: f32,
}

struct DualIDWithData {
    n1: u32,
    n2: u32,
    data: u32,
}

#[derive(Debug)]
struct QueueItem {
    id: u32,
    data: f32,
}

struct NN {
    input: Vec<Neuron>,
    hidden: Vec<Neuron>,
    output: Vec<Neuron>,
    weights: Vec<Weight>,
    lovers: Vec<DualIDWithData>,
    owners: Vec<DualIDWithData>,
    reward_grad: f32,
    ethaein: f32,
    queue: Vec<QueueItem>,
}

impl Weight {
    fn new() -> Self {
        Weight {
            weight: random_range(-1.0..=1.0),
            threshold: random_range(-0.9..=0.9),
        }
    }
}

impl NN {
    fn new() -> Self {
        let mut owners: Vec<DualIDWithData> = Vec::new();

        let mut weight_count = 0u32;

        let total_neurons = INOUT_SIZE[0] + INOUT_SIZE[1] + HIDDEN_SIZE;

        let mut weights: Vec<Weight> = Vec::new();
        for x in 0..total_neurons {
            for _ in 1..=5 {
                weights.push(Weight::new());
                owners.push(DualIDWithData {
                    n1: x,
                    n2: {
                        let generation = random_range((x as i32 - 20)..=(x as i32 + 20));
                        if generation < 1 {
                            1u32
                        } else if generation > total_neurons as i32 {
                            total_neurons
                        } else {
                            generation as u32
                        }
                    },
                    data: weight_count,
                });
                weight_count += 1;
            }
        }

        let mut input_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::INOUT_SIZE[0] {
            input_neurons.push({
                Neuron {
                    bias: random_range(-1.0..=1.0),
                    threshold: random_range(0.0..=0.9),
                    energy: 0.0,
                }
            });
        }

        let mut hidden_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::HIDDEN_SIZE {
            hidden_neurons.push({
                Neuron {
                    bias: random_range(-1.0..=1.0),
                    threshold: random_range(0.0..=0.9),
                    energy: 0.0,
                }
            });
        }

        let mut output_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::INOUT_SIZE[1] {
            output_neurons.push({
                Neuron {
                    bias: random_range(-1.0..=1.0),
                    threshold: random_range(0.0..=0.9),
                    energy: 0.0,
                }
            });
        }

        NN {
            input: input_neurons,
            hidden: hidden_neurons,
            output: output_neurons,
            weights: weights,
            lovers: Vec::new(),
            owners: owners,
            reward_grad: 1.0,
            ethaein: 0.0,
            queue: Vec::new(),
        }
    }
}

fn main() {
    println!(
        "YOLLM  Copyright (C) 2026  Max Kenien\nThis program comes with ABSOLUTELY NO WARRANTY;.\nThis is free software, and you are welcome to redistribute\nit under certain conditions; See GPL3.0."
    );

    let mut test = NN::new();
    for x in 1..=10000 {
        println!("{:?}", test.tick([0.0; 16]));
        println!("{:?}", test.queue.len());
        println!("{x}");
    }
}
