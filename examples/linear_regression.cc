import rahml;
import <iostream>;
import <vector>;
import <cassert>;
import <random>;

using rahml::Value;

int main() {
    // we are trying to get our model to predict y = 2x + 1
    const std::vector<double> xs{-2.0, -1.0, 0.0, 1.0, 2.0};

    std::mt19937 rng{42};
    rahml::Sequential model;
    model.emplace<rahml::Linear>(1, 1, rng);
    auto parameters = model.parameters();
    assert(parameters.size() == 2);
    Value &w = parameters[0];
    Value &b = parameters[1];
    w.set_data(0.0);
    b.set_data(0.0);

    const double learning_rate = 0.1;

    for (int step = 0; step < 100; ++step) {
        Value total_loss{0.0};
        for (double x_num : xs) {
            Value x{x_num};
            Value target{2.0 * x_num + 1.0};
            Value prediction = model.forward({x})[0];
            Value error = prediction - target;
            total_loss = total_loss + error * error; // add it on to running sum
        }
        // loss is the mean squared error
        Value loss = total_loss / Value{static_cast<double>(xs.size())};
        loss.backward(); // run backprop
        if (step % 10 == 0) {
            std::cout << "step = " << step << ", loss = " << loss.data() <<
            ", w = " << w.data() << ", b = " << b.data() << "\n";
        }
        for (Value &parameter : parameters) {
            parameter.set_data(parameter.data() -
                learning_rate * parameter.grad());
        }
    }
    std::cout << "learned w = " << w.data() << '\n';
    std::cout << "learned b = " << b.data() << '\n';

    assert(w.data() > 1.999 && w.data() < 2.001);
    assert(b.data() > 0.999 && b.data() < 1.001);
}