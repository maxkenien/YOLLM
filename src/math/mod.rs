use crate::DualIDWithData;
use crate::NN;
use crate::Neuron;
use crate::QueueItem;
use crate::Weight;
use crate::config;

impl Weight {
    fn send(self: &mut Self, value: f32) -> f32 {
        if value >= self.threshold {
            self.threshold = (self.threshold - value * config::WEIGHT_ECHO).clamp(0.0, 1.0);
            self.weight += value * config::WEIGHT_ECHO;
            return value * self.weight;
        } else {
            value * self.weight * 0.001
        }
    }
    fn decay(self: &mut Self) {
        self.weight = self.weight - config::WEIGHT_DECAY;
        self.threshold = self.threshold - config::WEIGHT_DECAY;
    }
    fn reward(self: &mut Self, reward_grad: &f32) {
        let reward = reward_grad * config::LEARNING_RATE;
        self.weight *= reward;
        self.threshold *= reward;
    }
}

impl Neuron {
    fn fire(self: &mut Self, value: f32, ethaein: &f32) -> f32 {
        let value = value + self.bias;
        let result = { (2.0 / (1.0f32 + 3.0f32.powf(-value))) - 1.0f32 };
        if result >= (self.threshold + self.energy - ethaein).clamp(-1.0, 1.0) {
            self.energy = result;
            return result;
        } else {
            return result * 0.001f32;
        }
    }
    fn decay(self: &mut Self) {
        self.bias = { self.bias - config::NEURON_DECAY }.clamp(0.0, f32::MAX);
        self.threshold = { self.threshold - config::NEURON_DECAY }.clamp(0.0, f32::MAX);
        self.energy = { self.energy - config::ENERGY_DECAY }.clamp(0.0, f32::MAX);
    }
    fn reward(self: &mut Self, reward_grad: &f32) {
        let reward = (self.energy * reward_grad) * config::LEARNING_RATE;
        self.bias *= reward;
        self.threshold *= reward;
    }
}

fn find_connections(owners: &Vec<DualIDWithData>, id: u32) -> Vec<[u32; 2]> {
    let mut found_ids = Vec::new();

    for connection in owners {
        if connection.n1 == id {
            found_ids.push([connection.n2, connection.data]);
        }
        if connection.n2 == id {
            found_ids.push([connection.n1, connection.data]);
        }
    }

    found_ids
}

fn neuron_mut<'a>(
    hidden: &'a mut [Neuron],
    output: &'a mut [Neuron],
    id: u32,
) -> Option<&'a mut Neuron> {
    let first_hidden_id = config::INOUT_SIZE[0];
    let first_output_id = first_hidden_id + config::HIDDEN_SIZE;

    if id >= first_hidden_id && id < first_output_id {
        hidden.get_mut((id - first_hidden_id) as usize)
    } else if id >= first_output_id {
        output.get_mut((id - first_output_id) as usize)
    } else {
        None
    }
}

impl NN {
    /// The tick function jsut does all the Neurons passes for one step then calls the subsystems
    pub fn tick(
        self: &mut Self,
        input: [f32; config::INOUT_SIZE[0] as usize],
    ) -> [f32; config::INOUT_SIZE[1] as usize] {
        let first_output_id = config::INOUT_SIZE[0] + config::HIDDEN_SIZE;
        let mut cache: Vec<QueueItem> = Vec::new();

        for (index, neuron) in self.input.iter_mut().enumerate() {
            let tmp = neuron.fire(input[index], &self.ethaein);

            for pair in find_connections(&self.owners, index as u32).iter() {
                if pair[0] < config::INOUT_SIZE[0] {
                    continue;
                }
                let weight = &mut self.weights[pair[1] as usize];

                let mut tmp = weight.send(tmp);
                tmp = match neuron_mut(&mut self.hidden, &mut self.output, pair[0]) {
                    Some(neuron) => neuron.fire(tmp, &self.ethaein),
                    None => 0.0,
                };

                if tmp != 0.0 {
                    cache.push(QueueItem {
                        id: pair[0],
                        data: tmp,
                    });
                }
            }
        }

        let mut output_cache: Vec<QueueItem> = Vec::new();
        let mut other_queue: Vec<QueueItem> = Vec::new();
        for item in std::mem::take(&mut self.queue) {
            if item.id >= first_output_id {
                output_cache.push(item);
            } else {
                other_queue.push(item);
            }
        }
        self.queue = other_queue;

        let output: [f32; config::INOUT_SIZE[1] as usize] = {
            let mut tmp = [0.0; config::INOUT_SIZE[1] as usize];
            for item in output_cache {
                tmp[(item.id - first_output_id) as usize] = item.data;
            }
            tmp
        };

        for item in self.queue.iter_mut() {
            let tmp = find_connections(&self.owners, item.id);

            for pair in tmp.iter() {
                if pair[0] < config::INOUT_SIZE[0] {
                    continue;
                }
                let weight = &mut self.weights[pair[1] as usize];

                let mut tmp = weight.send(item.data);
                tmp = match neuron_mut(&mut self.hidden, &mut self.output, pair[0]) {
                    Some(neuron) => neuron.fire(tmp, &self.ethaein),
                    None => 0.0,
                };

                if tmp != 0.0 {
                    cache.push(QueueItem {
                        id: pair[0],
                        data: tmp,
                    });
                }
            }
        }

        self.queue = cache;

        self.sub_systems();

        output
    }

    // The subsystems do a bunch of well sub systems eg decay reward habbian checks and such
    fn sub_systems(self: &mut Self) {
        for (index, neuron) in self.hidden.iter_mut().enumerate() {
            let hidden_id = config::INOUT_SIZE[0] + index as u32;
            if self
                .queue
                .iter()
                .any(|queue_item| queue_item.id == hidden_id)
            {
            } else {
                neuron.decay();
            }
            neuron.reward(&self.reward_grad);
        }
        for weight in self.weights.iter_mut() {
            weight.decay();
            weight.reward(&self.reward_grad);
        }
    }
}
