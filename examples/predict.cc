import rahml;
import <fstream>;
import <iostream>;
import <random>;
import <stdexcept>;
import <vector>;

using rahml::Value;

int main() {
    // create a new model with the same structure
    std::mt19937 rng{123}; // this rng doesn't matter b/c we will overwrite it

    rahml::Sequential model;
    model.emplace<rahml::Linear>(1, 1, rng);

    std::ifstream weights{"build/regression.weights"};

    // we need the weights to be able to continue
    if (!weights) {
        std::cerr << "Run make regression first\n";
        return 1;
    }

    try {
        rahml::load_weights(model, weights);

        // we only know x so there are no target columns
        // we take in one column of input from the user
        const auto data = rahml::load_csv(std::cin, 1, 0);

        for (const auto &example : data) {
            const double x = example.inputs[0];

            auto y = model.forward({Value{x}}); // what do we predict
            // with our weights?

            std::cout << x << " -> " << y[0].data() << '\n';
        }
    } catch (const std::runtime_error &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}