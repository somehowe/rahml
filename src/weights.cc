module rahml;

import <cmath>;
import <cstddef>;
import <istream>;
import <limits>;
import <ostream>;
import <sstream>;
import <stdexcept>;
import <string>;
import <vector>;

namespace rahml {

void save_weights(const Module &model, std::ostream &output) {
    const auto parameters = model.parameters();

    std::ostringstream text; // let's us write into the string
    // we want to be able to get back the exact same double
    // gives us the number of decimal digits needed to recover the original
    // double
    text.precision(std::numeric_limits<double>::max_digits10);

    // first line tells us how many parameters we should have
    text << "rahml-v1 " << parameters.size() << '\n';

    for (const Value &p : parameters) {
        if (!std::isfinite(p.data())) {
            throw std::runtime_error{
                "cannot save a nonfinite parameter"
            };
        }

        text << p.data() << '\n';
    }

    // if something went wrong when constructing the text or wasn't able to 
    // write to output then we throw
    if (!text || !(output << text.str())) {
        throw std::runtime_error{"could not write weights"};
    }
}

// we want to offer strong guarantee, that the model remains unchanged
// if loading fails. Basically we will just validate everything before updating
// we can't just create a backup because it would just copy shared_ptr
void load_weights(Module &model, std::istream &input) {
    auto parameters = model.parameters();

    const std::string header =
        "rahml-v1 " + std::to_string(parameters.size());

    std::string line;

    // need to make sure the first line matches with what we expect
    if (!std::getline(input, line) || line != header) {
        throw std::runtime_error{
            "wrong weight format or parameter count"
        };
    }

    // if the last weight is invalid we want to keep all the old ones
    std::vector<double> values;
    values.reserve(parameters.size());

    for (const Value &p : parameters) {
        // set_data would throw if this wasn't a leaf
        if (!p.is_leaf()) {
            throw std::logic_error{
                "parameters must be leaf values"
            };
        }

        if (!std::getline(input, line)) {
            throw std::runtime_error{"missing parameter"};
        }

        std::istringstream row{line};
        double value;
        char extra;

        // should only have one number on each line
        if (!(row >> value) || !std::isfinite(value) || (row >> extra)) {
            throw std::runtime_error{
                "expected one finite number per line"
            };
        }

        values.push_back(value);
    }

    // make sure there weren't any extra parameters
    if (std::getline(input, line) || input.bad() || !input.eof()) {
        throw std::runtime_error{
            "extra data or error reading weights"
        };
    }

    // now we know we can update every parameter
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        parameters[i].set_data(values[i]);
    }
}

} // namespace rahml