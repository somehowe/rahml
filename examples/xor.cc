import rahml;
import <cstddef>;
import <iostream>;
import <random>;
import <stdexcept>;
import <string>;
import <vector>;

int read_width(int argc, char* argv[]) {
    if (argc == 1) {
        return 8;
    }
    if (argc != 3 || std::string{argv[1]} != "--width") {
        throw std::invalid_argument{"expected --width N"};
    }

    const std::string text{argv[2]};
    std::size_t used = 0; // is the number of chars read
    int width = std::stoi(text, &used);
    if (width < 1 || used != text.size()) {
        throw std::invalid_argument{"width must be a positive integer"};
    }
    return width;
}

double predict(rahml::Module &model, double x0, double x1) {
    auto outputs = model.forward({rahml::Value{x0}, rahml::Value{x1}});
    // output vector should contain at least one element:
    return outputs.at(0).data();
}

int main(int argc, char *argv[]) {
    // Note that doing XOR is not possible without a non-linear function
    // like tanh

    int width; // determines number of neurons in hidden layer
    try {
        width = read_width(argc, argv);
    } catch (const std::logic_error&) {
        std::cerr << "Usage: " << argv[0] << " [--width POSITIVE_INTEGER]\n";
        return 2;
    }

    // -1 for false, and 1 for true
    const std::vector<rahml::Example> data {
        {{0.0, 0.0}, {-1.0}},
        {{0.0, 1.0}, {1.0}},
        {{1.0, 0.0}, {1.0}},
        {{1.0, 1.0}, {-1.0}}
    };
    std::mt19937 rng(42);
    rahml::Sequential model;
    // the hidden layers take in 2 input and width outputs
    // ith neuron calculates zi = w0x0 + w1x1 + b
    model.emplace<rahml::Linear>(2, width, rng);
    model.emplace<rahml::Tanh>();
    model.emplace<rahml::Linear>(width, 1, rng);
    // minimize our 33 parameters
    rahml::MeanSquaredError loss;
    rahml::SGD optimizer{model.parameters(), 0.2};
    rahml::Trainer trainer{model, loss, optimizer};

    for (int step = 0; step < 150; ++step) {
        const double mse = trainer.train_batch(data);
        if (step % 25 == 0) {
            std::cout << "step " << step << "  mse " << mse << '\n';
        }
    }

    std::size_t correct = 0;
    double squared_error = 0.0;

    std::cout << "x0  x1  target  prediction\n";
    for (const auto& example : data) {
        const double x0 = example.inputs[0];
        const double x1 = example.inputs[1];
        const double target = example.targets[0];
        // predict with the updated weights that we had calculated above using
        // SGD
        const double score = predict(model, x0, x1);

        const double error = score - target;
        squared_error += error * error;
        // if our prediction had the right sign then we mark it as correct
        if (score * target > 0.0) {
            ++correct;
        }

        std::cout << x0 << "   " << x1 << "   " << target
                << "      " << score << '\n';
    }

    const double final_mse = squared_error / static_cast<double>(data.size());
    std::cout << "correct " << correct << '/' << data.size()
            << "  final MSE " << final_mse << '\n';

    // what does it predict half way between them at non-valid xor?
    const std::vector<double> axis{0.0, 0.25, 0.5, 0.75, 1.0};

    // use fixed-point decimal notation with 3 digits of precision
    std::cout << std::fixed;
    std::cout.precision(3);
    std::cout << "x1 / x0";
    for (double x0 : axis) {
        std::cout << '\t' << x0;
    }
    std::cout << '\n';

    for (double x1 : axis) {
        std::cout << x1;
        for (double x0 : axis) {
            std::cout << '\t' << predict(model, x0, x1);
        }
        std::cout << '\n';
    }
    return (correct == data.size() && final_mse < 0.05) ? 0 : 1;
}