import rahml;
import <cstddef>;
import <iostream>;
import <random>;
import <stdexcept>;
import <string>;
import <vector>;
import <cmath>;
import <memory>;

// these are the training hyperparameters
struct Options {
    int width = 8;
    int epochs = 150;
    double learning_rate = 0.2;
    std::size_t batch_size = 4;
    unsigned seed = 42;
    std::string optimizer = "sgd";
};

// converts command line args into numbers above a minimum
int read_int(const std::string &text, int minimum) {
    std::size_t used = 0;
    int value = std::stoi(text, &used);

    // could be extra characters leftover
    if (used != text.size() || value < minimum) {
        throw std::invalid_argument{"invalid integer " + text};
    }

    return value;
}

Options read_options(int argc, char *argv[]) {
    Options options;

    // each option takes up two arguments, ex. --epochs 100
    for (int i = 1; i < argc; i += 2) {
        const std::string flag{argv[i]};

        // make sure it isn't the last argument
        if (i + 1 == argc) {
            throw std::invalid_argument{
                "missing value for " + flag
            };
        }

        const std::string text{argv[i + 1]};

        if (flag == "--width") {
            options.width = read_int(text, 1);

        } else if (flag == "--epochs") {
            options.epochs = read_int(text, 1);

        } else if (flag == "--batch-size") {
            options.batch_size = read_int(text, 1);

        } else if (flag == "--seed") {
            options.seed = read_int(text, 0);

        } else if (flag == "--lr") {
            std::size_t used = 0;
            const double rate = std::stod(text, &used);

            if (used != text.size() ||
                !std::isfinite(rate) || rate <= 0.0) {
                throw std::invalid_argument{
                    "expected a positive learning rate"
                };
            }

            options.learning_rate = rate;

        } else if (flag == "--optimizer") {
            if (text != "sgd" && text != "momentum") {
                throw std::invalid_argument{
                    "expected sgd or momentum"
                };
            }

            options.optimizer = text;

        } else {
            throw std::invalid_argument{
                "unknown option " + flag
            };
        }
    }

    return options;
}

double predict(rahml::Module &model, double x0, double x1) {
    auto outputs = model.forward({rahml::Value{x0}, rahml::Value{x1}});
    // output vector should contain at least one element:
    return outputs.at(0).data();
}

int main(int argc, char *argv[]) {
    // Note that doing XOR is not possible without a non-linear function
    // like tanh

    Options options;

    try {
        options = read_options(argc, argv);
    } catch (const std::logic_error &error) {
        std::cerr << error.what() << '\n'
                  << "Usage: " << argv[0]
                  << " [--width N] [--epochs N] [--lr RATE]"
                  << " [--batch-size N] [--seed N]"
                  << " [--optimizer sgd|momentum]\n";

        return 2;
    }

    // -1 for false, and 1 for true
    const std::vector<rahml::Example> data {
        {{0.0, 0.0}, {-1.0}},
        {{0.0, 1.0}, {1.0}},
        {{1.0, 0.0}, {1.0}},
        {{1.0, 1.0}, {-1.0}}
    };

    std::mt19937 rng{options.seed};

    rahml::Sequential model;

    model.emplace<rahml::Linear>(2, options.width, rng);
    model.emplace<rahml::Tanh>();
    model.emplace<rahml::Linear>(options.width, 1, rng);

    // we don't know which optimizer the user wants so we need a ptr to it
    // it owns whichever derived object the user chooses
    std::unique_ptr<rahml::Optimizer> optimizer;

    if (options.optimizer == "momentum") {
        optimizer = std::make_unique<rahml::MomentumSGD>(
            model.parameters(), options.learning_rate);
    } else {
        optimizer = std::make_unique<rahml::SGD>(
            model.parameters(), options.learning_rate);
    }

    rahml::MeanSquaredError loss;
    rahml::Trainer trainer{model, loss, *optimizer};

    // train_epoch shuffles the examples, so keep the
    // original order for printing our predictions
    auto training = data;

    for (int epoch = 0; epoch < options.epochs; ++epoch) {
        const double mse = trainer.train_epoch(
            training, options.batch_size, rng
        );

        if ((epoch + 1) % 25 == 0 ||
            epoch + 1 == options.epochs) {
            std::cout << "epoch " << epoch + 1
                      << "  mse " << mse << '\n';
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