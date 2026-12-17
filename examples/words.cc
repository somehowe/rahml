import rahml.tensor;
import <algorithm>;
import <array>;
import <cmath>;
import <cstddef>;
import <fstream>;
import <iostream>;
import <istream>;
import <random>;
import <span>;
import <sstream>;
import <stdexcept>;
import <string>;
import <vector>;

using rahml::tensor::Tensor;
using rahml::tensor::Variable;
using Id = std::size_t;
using Context = std::array<Id, 3>;

// forget the oldest word and add the newest one
void append(Context &c, Id word) {
    c = {c[1], c[2], word};
}

// find the ID of the highest scoring word
Id best(const Tensor<double, 2> &scores) {
    // token zero is padding
    // we never generate it.
    const auto row = scores.values();

    return std::max_element(row.begin() + 1, row.end()) - row.begin();
}

// use the same probabilities for display and sampling, no padding
std::discrete_distribution<Id> word_distribution(const Tensor<double, 2> &scores) {
    const auto row = scores.values().subspan(1);
    const double peak = *std::max_element(row.begin(), row.end());

    // subtract the maximum as in cross-entropy
    // the distribution normalize the weights for us,
    // so we don't have to divide by their sum.
    std::vector<double> weights;
    weights.reserve(row.size());
    for (double score : row) {
        weights.push_back(std::exp(score - peak));
    }

    return std::discrete_distribution<Id>(weights.begin(), weights.end());
}

void show_predictions(std::vector<double> probabilities,
                      const std::vector<std::string> &vocab) {
    std::cout << "\nNext word probabilities\n"
              << "-----------------------\n" << std::fixed;
    std::cout.precision(2);

    // mark each winner in this copy so sampling still uses every word.
    for (Id i = 0; i < 5 && i < probabilities.size(); ++i) {
        const auto top = std::max_element(probabilities.begin(), probabilities.end());
        const Id id = 1 + (top - probabilities.begin());
        const auto &word = vocab[id];

        std::cout.width(14);
        std::cout << std::left << (word == "." ? "<end>" : word)
                  << ' ' << *top * 100 << "%\n";
        *top = -1;
    }
}

int main(int argc, char *argv[]) {
    bool code = false, sample = false, seeded = false;
    unsigned seed = 0;

    // read options up to the first word in the prompt.
    int first = 1;
    while (first < argc) {
        const std::string flag{argv[first]};
        if (flag == "--code") {
            code = true;
        } else if (flag == "--sample") {
            sample = true;
        } else if (flag == "--seed") {
            if (++first == argc) throw std::invalid_argument{"missing seed"};
            const std::string text{argv[first]};
            std::istringstream in{text};
            if (text.find_first_not_of("0123456789") != std::string::npos ||
                !(in >> seed)) {
                throw std::invalid_argument{"expected a nonnegative integer seed"};
            }
            seeded = true;
        } else {
            break;
        }
        ++first;
    }

    if (seeded && !sample) {
        throw std::invalid_argument{"use --seed with --sample"};
    }
    if ((code || sample) && first == argc) {
        throw std::invalid_argument{"give a prompt after the options"};
    }

    // read either our example sentences or standard input
    std::ifstream file;

    if (!code) file.open("examples/phrases.txt");

    std::istream &input = code ? std::cin : file;

    if (!input) {
        throw std::runtime_error{"could not open phrases.txt"};
    }

    // the index of each word in vocab is its ID
    // ID 0 represents the beginning of a sentence
    std::vector<std::string> vocab{"<start>"};

    // only training can add new words
    auto id = [&](const std::string &word, bool training = false) -> Id {
        for (Id i = 0; i < vocab.size(); ++i) {
            if (vocab[i] == word) return i;
        }

        if (!training) {
            throw std::invalid_argument{"unknown word: " + word};
        }

        vocab.push_back(word);
        return vocab.size() - 1;
    };

    // each target gets the three words just before it on its line
    std::vector<Id> train, targets;

    for (std::string line; std::getline(input, line); ) {
        if (code) {
            // keep underscores in names and forward slashes in comment markers
            for (char &ch : line) {
                if (!(ch >= 'a' && ch <= 'z') &&
                    !(ch >= 'A' && ch <= 'Z') &&
                    !(ch >= '0' && ch <= '9') &&
                    ch != '_' && ch != '/') {
                    ch = ' ';
                }
            }
        }

        // skip empty lines
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }

        // the period tells us when to stop generating
        std::istringstream in{line + " ."};

        // initially {0, 0, 0}
        Context c{};

        for (std::string word; in >> word; ) {
            const Id next = id(word, true);

            // store the previous three words as the input
            train.insert(train.end(), c.begin(), c.end());

            // the current word is what we want to predict
            targets.push_back(next);

            append(c, next);
        }
    }

    if (targets.empty()) {
        throw std::runtime_error{"empty training file"};
    }

    // construct the context for the client's prompt
    Context c{};

    for (int i = first; i < argc; ++i) {
        append(c, id(argv[i]));
    }

    // initialize the trainable parameters
    std::mt19937 rng{42};
    std::uniform_real_distribution<double> dist{-0.5, 0.5};

    auto matrix = [&](Id rows, Id cols) {
        Tensor<double, 2> data{{rows, cols}};

        for (double &v : data.values()) {
            v = dist(rng);
        }

        return Variable<double, 2>{data};
    };

    // each word has four trainable numbers
    auto table = matrix(vocab.size(), 4);

    // Three words with four numbers each give us twelve inputs
    auto weights = matrix(12, 16);

    Variable<double, 1> bias{Tensor<double, 1>{{16}}};

    // one output score for every word in the vocabulary
    auto output = matrix(16, vocab.size());

    // forward pass through the neural network
    auto predict = [&](std::span<const Id> ids) {
        const auto x = table.embedding(ids, 3);

        const auto h = x.matmul(weights).add_bias(bias).tanh();

        return h.matmul(output);
    };

    // use mini-batches when training on our source code
    const Id batch = code ? 64 : targets.size();
    const int epochs = code ? 8 : 500;

    for (int epoch = 0; epoch < epochs; ++epoch) {
        for (Id i = 0; i < targets.size(); i += batch) {
            // the final batch could be smaller
            const Id n = std::min(batch, targets.size() - i);

            // each target has three input IDs
            const auto x = std::span{train}.subspan(3 * i, 3 * n);
            const auto y = std::span{targets}.subspan(i, n);

            const auto loss = predict(x).cross_entropy(y);

            loss.backward();

            // update each trainable parameter using SGD
            table.step(0.5);
            weights.step(0.5);
            bias.step(0.5);
            output.step(0.5);
        }
    }

    // with a prompt, feed each prediction back into the next context
    if (argc > first) {
        // changing the sampling seed should never change the trained model
        std::mt19937 sampler;
        if (sample) sampler.seed(seeded ? seed : std::random_device{}());

        std::cout << "Context:";
        for (Id word : c) {
            if (word != 0) std::cout << ' ' << vocab[word];
        }
        std::cout << '\n';

        // limit generation in case the network starts repeating itself
        for (int i = 0; i < 12; ++i) {
            const auto scores = predict(c);
            auto pick = word_distribution(scores.data());
            if (i == 0) {
                show_predictions(pick.probabilities(), vocab);
                std::cout << "\nGenerated:";
                for (int j = first; j < argc; ++j) std::cout << ' ' << argv[j];
                if (code) std::cout << " ->";
            }

            // index 0 in the distribution corresponds to word ID 1
            const Id next = sample ? 1 + pick(sampler)
                                   : best(scores.data());

            // reached the end of the sentence
            if (vocab[next] == ".") {
                std::cout << (code ? "\n" : ".\n");
                return 0;
            }

            std::cout << ' ' << vocab[next];

            append(c, next);
        }

        std::cout << '\n';
        return 0;
    }

    // without a prompt, check four combinations held out of phrases.txt
    const char *test[][4]{
        {"the", "cats", "say", "meow"},
        {"my", "dogs", "say", "woof"},
        {"our", "cats", "eat", "fish"},
        {"your", "dogs", "eat", "bones"}
    };

    int correct = 0;
    double loss = 0, baseline = 0;

    for (const auto &p : test) {
        Context c{id(p[0]), id(p[1]), id(p[2])};

        const Id answer[]{id(p[3])};

        const auto scores = predict(c);
        const Id next = best(scores.data());

        if (next == answer[0]) ++correct;

        // how often did the correct word occur during training?
        const double count =
            std::count(targets.begin(), targets.end(), answer[0]);

        // compare against a model that only knows word frequencies
        baseline -= std::log(count / targets.size());

        loss += scores.cross_entropy(answer).item();

        std::cout << p[0] << ' ' << p[1] << ' ' << p[2]
                  << " -> " << vocab[next]
                  << " (expected " << p[3] << ")\n";
    }

    std::cout << correct << "/4 held-out prompts correct\n"
              << "unigram loss = " << baseline / 4 << '\n'
              << "model loss = " << loss / 4 << '\n'
              << "perplexity = " << std::exp(loss / 4) << '\n';

    return correct == 4 && loss < baseline ? 0 : 1;
}
