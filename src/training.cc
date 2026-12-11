module rahml;

import <cmath>;
import <cstddef>;
import <stdexcept>;
import <utility>;
import <vector>;

namespace rahml {

Value MeanSquaredError::evaluate(const std::vector<Value> &predictions,
                                 const std::vector<double> &targets) const {
    if (predictions.empty() || predictions.size() != targets.size()) {
        throw std::invalid_argument{
            "MSE requires equal, nonempty predictions and targets"
        };
    }

    Value total{0.0};
    for (std::size_t i = 0; i < predictions.size(); ++i) {
        Value error = predictions[i] - targets[i];
        total = total + error * error;
    }
    return total / static_cast<double>(predictions.size());
}

// SGD optimizer{model.parameters(), 0.1}; is example of how we will construct
// it and those weights will basically be gone, so we have to move them.
SGD::SGD(std::vector<Value> parameters, double learning_rate)
    : parameters_{std::move(parameters)}, learning_rate_{learning_rate} {
    if (!std::isfinite(learning_rate_) || learning_rate_ < 0.0) {
        // double can be +inf, -inf, or NaN and we don't want any of them
        throw std::invalid_argument{
            "SGD requires a finite, nonnegative learning rate"
        };
    }
}

void SGD::zero_grad() {
    // zero all the gradients for the weights
    for (Value& p : parameters_) {
        p.zero_grad();
    }
}

// Stochastic Gradient Descent
void SGD::step() {
    for (Value& p : parameters_) {
        // idea is we want to go in the direction that will minimize
        // the loss
        p.set_data(p.data() - learning_rate_ * p.grad());
    }
}

double Trainer::train_batch(const std::vector<Example> &batch) {
    if (batch.empty()) {
        throw std::invalid_argument{
            "train_batch requires at least one example"
        };
    }

    Value total{0.0};
    for (const Example& example : batch) {
        std::vector<Value> inputs(example.inputs.begin(), example.inputs.end());
        auto predictions = model_.forward(inputs);
        // what is the loss across all the examples?
        total = total + loss_.evaluate(predictions, example.targets);
    }

    Value mean = total / static_cast<double>(batch.size());
    const double loss_before_update = mean.data();

    optimizer_.zero_grad(); // make sure we don't have any leftover grads
    mean.backward();
    // improve the weights based on the grads
    optimizer_.step();

    return loss_before_update;
}

} // namespace rahml