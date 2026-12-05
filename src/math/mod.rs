use crate::Neuron;
use crate::NN;

impl Neuron {
    fn ligmoid(value: &f32, threshold: &f32) -> f32 {
        let result = {( 2.0 / ( 1.0f32 + 3.0f32.powf( -value ))) -1.0f32 };
        if &result >= threshold {
            return result;
        } else {
            return result * 0.001f32;
        }
    }
}

impl NN {
    pub fn forward(self: &Self) -> Vec<f32> {

        vec![0.0]
    }
}