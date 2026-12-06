use rand::{random, random_range};

mod math;
mod config;

struct Neuron {
    id: u32,
    bias: f32,
    threshold: f32,
    energy: f32, // helps with reward and stoping overfiring 
}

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

struct NN {
    input: Vec<Neuron>,
    hidden: Vec<Neuron>,
    output: Vec<Neuron>,
    weights: Vec<Weight>,
    lovers: Vec<DualIDWithData>,
    owners: Vec<DualIDWithData> 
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

        let mut weights: Vec<Weight> = Vec::new();
        for x in 1..=config::INOUT_SIZE[0] {
            for _ in 1..=5 {
                weights.push(Weight::new(&weight_count));
                owners.push(DualIDWithData {
                    n1: x.clone(),
                    n2: x.clone() + 1,
                    data: weight_count.clone(),
                });
                weight_count += 1;
            }
        }

        for x in 1..=config::HIDDEN_SIZE {
            for y in 1..=5 {
                weights.push(Weight::new(&weight_count));
                owners.push(DualIDWithData {
                    n1: weight_count,
                    n2: x,
                    data: x + y,
                });
                weight_count += 1;
            }
        }

        for x in 1..=config::INOUT_SIZE[1] {
            for y in 1..=5 {
                weights.push(Weight::new(&weight_count));
                owners.push(DualIDWithData {
                    n1: weight_count,
                    n2: x,
                    data: x + y,
                });
                weight_count += 1;
            }
        }

        let mut input_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::INOUT_SIZE[0] {
            input_neurons.push({
                Neuron { id: neuron_count.clone(), bias: random(), threshold: random_range(-0.9..=0.9), energy: 0.0 }
            });
            neuron_count += 1;
        }

        let mut hidden_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::HIDDEN_SIZE {
            hidden_neurons.push({
                Neuron { id: neuron_count.clone(), bias: random(), threshold: random_range(-0.9..=0.9), energy: 0.0 }
            });
            neuron_count += 1;
        }

        let mut output_neurons: Vec<Neuron> = Vec::new();
        for _ in 1..=config::INOUT_SIZE[1] {
            output_neurons.push({
                Neuron { id: neuron_count.clone(), bias: random(), threshold: random_range(-0.9..=0.9), energy: 0.0 }
            });
            neuron_count += 1;
        }

        NN {
            input: input_neurons,
            hidden: hidden_neurons,
            output: output_neurons,
            weights: weights,
            lovers: Vec::new(),
            owners: owners
        }
    }
}

fn main() {
    let test = NN::new();
    println!("{}", std::mem::size_of_val(&test));
}
