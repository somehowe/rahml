import rahml;
import <iostream>;
import <vector>;
import <cassert>;
import <random>;
import <fstream>;
import <stdexcept>;

using rahml::Value;

int main() {
    // we are trying to get our model to predict y = 2x + 1
    std::ifstream file{"examples/linear_regression.csv"}; // RAII, no file.close() needed
    if (!file) {
        std::cerr << "Could not open examples/linear_regression.csv\n";
        return 1;
    }

    std::vector<rahml::Example> data;
    // data will now be the examples that we can use 
    try {
        // each row has one input x and one target y
        data = rahml::load_csv(file, 1, 1);
    } catch (const std::runtime_error &error) {
        std::cerr << error.what() << '\n';
        return 1;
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

    // save everything our model has learned
    try {
        // this will create the file if it doesn't exist yet
        std::ofstream weights{"build/regression.weights"};

        if (!weights) {
            throw std::runtime_error{
                "could not open or create weights file"
            };
        }

        rahml::save_weights(model, weights);

        weights.close(); // some output may still be buffered, so we close it

        if (!weights) {
            throw std::runtime_error{
                "could not finish saving weights"
            };
        }
    } catch (const std::runtime_error &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }

    // compare this with what the new program predicts
    std::cout << "3 -> " << model.forward({Value{3.0}})[0].data()
            << '\n';
}