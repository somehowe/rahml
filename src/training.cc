module rahml;

import <cmath>;
import <cstddef>;
import <stdexcept>;
import <utility>;
import <vector>;
import <algorithm>;
import <random>;
import <span>;

namespace rahml {

Value MeanSquaredError::evaluate(const std::vector<Value> &predictions,
                                 const std::vector<double> &targets) const {
    if (predictions.empty() || predictions.size() != targets.size()) {
        throw std::invalid_argument{
            "MSE requires equal, nonempty predictions and targets"
        };
    }

    Value total = Value::constant(0.0);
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

// Momentum SGD update for each parameter:
// v_t = momentum * v_(t-1) + gradient
// w_t = w_(t-1) - learning_rate * v_t
// Each parameter starts with zero velocity.
MomentumSGD::MomentumSGD(std::vector<Value> parameters,
                         double learning_rate, double momentum)
    : parameters_{std::move(parameters)}, // we take it by value above
      velocity_(parameters_.size(), 0.0), //all parameters start with 0 velocity
      learning_rate_{learning_rate},
      momentum_{momentum} {

    if (!std::isfinite(learning_rate_) || learning_rate_ < 0.0) {
        throw std::invalid_argument{
            "MomentumSGD requires a finite, nonnegative learning rate"
        };
    }

    if (!std::isfinite(momentum_) ||
        momentum_ < 0.0 || momentum_ >= 1.0) {
        throw std::invalid_argument{
            "momentum must be in [0, 1)"
        };
    }
}

void MomentumSGD::zero_grad() {
    // clear the gradients but keep the velocity from the last batch
    // if we cleared velocities we would just be doing SGD again
    for (Value& p : parameters_) {
        p.zero_grad();
    }
}

void MomentumSGD::step() {
    for (std::size_t i = 0; i < parameters_.size(); ++i) {
        Value &p = parameters_[i];

        // keep some of our previous velocity and add the new gradient
        velocity_[i] = momentum_ * velocity_[i] + p.grad();

        // update the parameter using its velocity
        p.set_data(p.data() - learning_rate_ * velocity_[i]);
    }
}

double Trainer::train_batch(const std::vector<Example> &batch) {
    return train_batch_view(batch);
}

// trains the model one batch of examples and does one optimizer update
double Trainer::train_batch_view(std::span<const Example> batch) {
    if (batch.empty()) {
        throw std::invalid_argument{
            "train_batch requires at least one example"
        };
    }

    Value total = Value::constant(0.0); // no need to be value as not parameter
    for (const Example& example : batch) {
        // training inputs are given to us, we don't need to learn them, so no
        // need for gradients
        std::vector<Value> inputs;
        inputs.reserve(example.inputs.size());
        for (double x : example.inputs) {
            inputs.push_back(Value::constant(x));
        }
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

// go through the batches in the specified batch size 
//   through their data in random order
// doing a smaller batch size will let them use less memory, and it will
//   also give earlier feedback to our weights
double Trainer::train_epoch(std::vector<Example>& data,
                            std::size_t batch_size,
                            std::mt19937& rng) {
    if (data.empty() || batch_size == 0) {
        throw std::invalid_argument{
            "train_epoch requires data and a positive batch size"
        };
    }

    std::shuffle(data.begin(), data.end(), rng); // rearranges examples
    // in the vector into a random order

    std::span<const Example> remaining{data};
    double total_loss = 0.0;

    // go through all the batches choosing the ramining size if not enough
    // left to create one
    while (!remaining.empty()) {
        const auto count = std::min(batch_size, remaining.size());
        const auto batch = remaining.first(count);

        const double batch_mean = train_batch_view(batch);
        total_loss += batch_mean * static_cast<double>(count);

        remaining = remaining.subspan(count);
    }

    // return the epoch mean
    return total_loss / static_cast<double>(data.size());
}

} // namespace rahml