import rahml;
import <cassert>;
import <cmath>;
import <iostream>;
import <random>;
import <vector>;

using rahml::Value;

// this is abstraction, the client is able to make their own
class Square final : public rahml::Module {
public:
    std::vector<Value> forward(const std::vector<Value>& inputs) override {
        std::vector<Value> outputs;
        outputs.reserve(inputs.size());

        for (const Value& x : inputs) {
            outputs.push_back(x * x);
        }

        return outputs;
    }

    // nothing to train in this layer
    std::vector<Value> parameters() const override {
        return {};
    }
};

void check_square() {
    rahml::Sequential model;
    model.emplace<Square>();

    std::vector<Value> x{Value{-2.0}, Value{3.0}};

    auto y = model.forward(x);

    assert(model.parameters().empty());
    assert(y.size() == 2);

    assert(y[0].data() == 4.0);
    assert(y[1].data() == 9.0);

    // each derivative is 2x
    (y[0] + y[1]).backward();

    assert(x[0].grad() == -4.0);
    assert(x[1].grad() == 6.0);

    // using the same square twice gives 4x
    (y[1] + y[1]).backward();

    assert(x[1].grad() == 12.0);
}

void check_prediction(rahml::Module &model, double x0, double x1) {
    auto y = model.forward({Value{x0}, Value{x1}});

    assert(y.size() == 2);

    const double sum = y[0].data();
    const double difference = y[1].data();

    std::cout << x0 << ", " << x1 << " -> "
              << sum << ", " << difference << '\n';

    // bit of a higher tolerance b/c using SGD
    assert(std::abs(sum - (x0 + x1)) < 0.01);
    assert(std::abs(difference - (x0 - x1)) < 0.01);
}

// Train the network to learn f(x0, x1) = (x0 + x1, x0 - x1).
// The first output predicts the sum and the second predicts the difference.
// first time we have done it with multiple outputs; we are also learning
// a linear relationship through a non-linear activation
int main() {
    check_square();

    // we want the first neuron to add and the second to subtract
    std::vector<rahml::Example> data;

    // 9 training examples, no need for CSV loading as very simple
    for (double x0 : {-1.0, 0.0, 1.0}) {
        for (double x1 : {-1.0, 0.0, 1.0}) {
            data.push_back({{x0, x1}, {x0 + x1, x0 - x1}});
        }
    }
    std::mt19937 rng{42};

    // setting up our neural net
    rahml::Sequential model;

    model.emplace<rahml::Linear>(2, 6, rng);
    model.emplace<Square>();
    model.emplace<rahml::Linear>(6, 2, rng);

    rahml::MeanSquaredError loss;
    rahml::SGD optimizer{model.parameters(), 0.2};
    rahml::Trainer trainer{model, loss, optimizer};

    // train the neural network
    for (int step = 0; step < 500; ++step) {
        // doing full_batch gradient descent here, b/c passing everything in
        const double mse = trainer.train_batch(data);

        if (step % 100 == 0) {
            std::cout << "step " << step << "  mse " << mse << '\n';
        }
    }
    // none of these pairs were in the training data
    std::cout << "x0, x1 -> sum, difference\n";

    check_prediction(model, 3.0, 2.0);
    check_prediction(model, -3.0, -2.0);
    check_prediction(model, 0.5, -0.25);
}