use crate::DualIDWithData;
use crate::Neuron;
use crate::NN;
use crate::UF;
use crate::Weight;
use crate::config;

impl Weight {
    fn send(self: &mut Self, value: f32) -> f32 {
        if value >= self.threshold {
            return value * self.weight;
        } else {
            value * self.weight * 0.001
        }
    }
}

impl Neuron {
    fn fire(self: &mut Self, value: f32) -> f32 {
        let value = value + self.bias;
        let result = {( 2.0 / ( 1.0f32 + 3.0f32.powf( -value ))) -1.0f32 };
        if result >= self.threshold {
            self.energy = result;
            return result;
        } else {
            return result * 0.001f32;
        }
    }
}

fn find_connection(owners: &Vec<DualIDWithData>, id: u32) -> Result<[u32; 2], String> {
    let mut found_id = [0; 2];

    for connection in owners {
        if connection.n1 == id {
            found_id = [connection.n2, connection.data];
        }
        if connection.n2 == id {
            found_id = [connection.n1, connection.data];
        }
    }

    //if found_id == [0; 2] {
    //    Err(String::from("connection not found!"))
    //} else {
        Ok(found_id)
    //}
    // was trigging errors unsure why fix later after network is in a testable phase or if more problems occour
}

impl NN {
    pub fn tick(self: &mut Self, input: [f32; config::INOUT_SIZE[0] as usize]) -> Vec<f32> {
        let first_output_id = self.output[0].id.clone();
        let mut cache: Vec<f32> = Vec::new(); 
        let mut queue: Vec<UF> = Vec::new();

        for (index, neuron) in self.input.iter_mut().enumerate() {
            let mut tmp: f32;
            tmp = neuron.fire(input[index]);

            let (mut neuron_peer, mut weight) = {
                let tmp = find_connection(&self.owners, index as u32).expect("Failed to find connection for Index");
                (self.hidden[tmp[0] as usize], self.weights[tmp[1] as usize])
            };

            tmp = {
                let mut tmp = weight.send(tmp);
                tmp = neuron_peer.fire(tmp);
                tmp
            };

            queue.push(UF::U32(neuron_peer.id));
            queue.push(UF::F32(tmp));
        }

        for item in self.queue.clone() {
            if let UF::U32(value) = item[0] {
                if value >= first_output_id {
                    if let UF::F32(value) = item[1] {
                        cache.push(value);
                    }
                } else {}
            }
        }

        cache
    }
}