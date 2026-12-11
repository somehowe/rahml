import rahml;
import <iostream>;
import <vector>;
import <cassert>;
import <random>;

using rahml::Value;

int main() {
    // we are trying to get our model to predict y = 2x + 1
    const std::vector<double> xs{-2.0, -1.0, 0.0, 1.0, 2.0};
    std::vector<rahml::Example> data;
    for (double x : xs) {
        data.push_back({{x}, {2.0 * x + 1.0}});
    }

    std::mt19937 rng{42};
    rahml::Sequential model;
    model.emplace<rahml::Linear>(1, 1, rng);
    auto parameters = model.parameters();
    assert(parameters.size() == 2);
    Value &w = parameters[0];
    Value &b = parameters[1];
    w.set_data(0.0);
    b.set_data(0.0);
    
    rahml::MeanSquaredError loss;
    rahml::SGD optimizer{parameters, 0.1};
    rahml::Trainer trainer{model, loss, optimizer};

    for (int step = 0; step < 100; ++step) {
        const double old_w = w.data();
        const double old_b = b.data();
        const double batch_loss = trainer.train_batch(data);

        if (step % 10 == 0) {
            std::cout << "step = " << step << ", loss = " << batch_loss
                    << ", w = " << old_w << ", b = " << old_b << '\n';
        }
    }
    std::cout << "learned w = " << w.data() << '\n';
    std::cout << "learned b = " << b.data() << '\n';

    assert(w.data() > 1.999 && w.data() < 2.001);
    assert(b.data() > 0.999 && b.data() < 1.001);
}