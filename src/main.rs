use rand::{random, random_range};

mod math;
mod config;

enum UandF {
    U(u32),
    F(f32)
}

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

struct NN {
    input: Vec<Neuron>,
    hidden: Vec<Neuron>,
    output: Vec<Neuron>,
    lovers: Vec<[UandF; 3]>, // store the id of 2 neurons and everytime they fire together increase the third applying the mod 
    owners: Vec<u32> // this stores the connections between neurons the id of 2 neurons and one weight
}

impl Weight {
    fn new(id: &u32) -> Self {
        Weight { id: id.clone(), weight: random(), threshold: random()}
    }
}

impl NN {
    fn new() -> Self {
        let mut owners: Vec<u32> = Vec::new();
            
        let mut weight_count = 1u32;
        let mut neuron_count= 1u32;

        let mut input_weights: Vec<Weight> = Vec::new();
        for x in 1..=config::INOUT_SIZE[0] {
            for y in 1..=5 {
                input_weights.push(Weight::new(&weight_count));
                owners.push(weight_count.clone());
                owners.push(x.clone());
                owners.push((&x + &y));
                weight_count += 1;
        }}

        let mut weights: Vec<Weight> = Vec::new();
        for x in 1..=config::HIDDEN_SIZE {
            for y in 1..=5 {
                weights.push(Weight::new(&weight_count));
                owners.push(weight_count.clone());
                owners.push(x.clone());
                owners.push((&x + &y));
        }}

        let mut output_weights: Vec<Weight> = Vec::new();
        for x in 1..=config::INOUT_SIZE[1] {
            for y in 1..=5 {
                output_weights.push(Weight::new(&weight_count));
                owners.push(weight_count.clone());
                owners.push(x.clone());
                owners.push((&x + &y));
                weight_count += 1;
        }}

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
            lovers: Vec::new(),
            owners: owners
        }
    }
}

fn main() {
    let test = NN::new();
}
