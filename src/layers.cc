module rahml;

import <cstddef>;
import <random>;
import <stdexcept>;
import <vector>;

namespace rahml {

Linear::Linear(int input_count, int output_count, std::mt19937 &rng) {
    if (input_count <= 0 || output_count <= 0) {
        throw std::invalid_argument{
            "Linear needs positive input and output counts"
        };
    }
    std::uniform_real_distribution<double> draw{-0.5, 0.5};
    neurons_.reserve(output_count);

    for (int i = 0; i < output_count; ++i) {
        // put a neuron onto the back and take as reference
        auto &neuron = neurons_.emplace_back();
        // need input_count weights for each neuron from last layer
        neuron.weights.reserve(input_count);
        // start each weight at a random number between -0.5 and 0.5
        for (int j = 0; j < input_count; ++j) {
            neuron.weights.emplace_back(draw(rng));
        }
    }
}
std::vector<Value> Linear::forward(const std::vector<Value> &inputs) {
    // the number of weights need to match up with the inputs, so each
    // matches to one
    if (neurons_.empty() || 
        inputs.size() != neurons_.front().weights.size()) {
        throw std::invalid_argument{
            "Linear recieved the wrong number of inputs"
        };
    }
    std::vector<Value> outputs;
    outputs.reserve(neurons_.size());
    for (const auto &neuron : neurons_) {
        Value sum = neuron.bias;
        for (std::size_t j = 0; j < inputs.size(); ++j) {
            sum = sum + neuron.weights[j] * inputs[j];
        }
        outputs.push_back(sum);
    }
    return outputs;
}
std::vector<Value> Linear::parameters() const {
    std::vector<Value> result;
    for (const auto &neuron : neurons_) {
        result.insert(result.end(), 
        neuron.weights.begin(), neuron.weights.end());
        result.push_back(neuron.bias);
    }
    return result;
}

std::vector<Value> Tanh::forward(const std::vector<Value>& inputs) {
    // just apply tanh to every value
    std::vector<Value> outputs;
    outputs.reserve(inputs.size());
    for (const Value& input : inputs) {
        outputs.push_back(input.tanh());
    }
    return outputs;
}

} // namespace rahml

