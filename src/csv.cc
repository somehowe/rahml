module rahml;

import <cmath>;
import <cstddef>;
import <istream>;
import <sstream>;
import <stdexcept>;
import <string>;
import <utility>;
import <vector>;

namespace rahml {

std::vector<Example> load_csv(std::istream &input,
                              std::size_t input_count,
                              std::size_t target_count) {
    if (input_count == 0) {
        throw std::invalid_argument{
            "CSV requires at least one input column"
        };
    }
    // note that we don't check target_count is 0
    // this is because we can use this later to create predictions for inference

    std::vector<Example> data;
    std::string line;
    std::size_t row_number = 0;

    // each line represents one training example
    while (std::getline(input, line)) {
        ++row_number;
        std::istringstream row{line};
        Example example;

        // this will be used for printing error message, so we can be more exact
        const std::string where =
            "CSV row " + std::to_string(row_number) + ": ";

        while (true) {
            double value;
            if (!(row >> value) || !std::isfinite(value)) {
                throw std::runtime_error{
                    where + "expected a finite number"
                };
            }

            // Ex. if we have 2 inputs and the row is 1,2,3
            // then 1 and 2 are inputs and 3 is our target
            if (example.inputs.size() < input_count) {
                example.inputs.push_back(value);
            } else {
                example.targets.push_back(value);
            }

            // skip any whitespace after the number
            row >> std::ws;
            if (row.eof()) break;

            // if there is anything left it should be a comma
            if (row.get() != ',') {
                throw std::runtime_error{
                    where + "expected a comma"
                };
            }
        }

        // make sure we actually got the right number of columns
        if (example.inputs.size() != input_count ||
            example.targets.size() != target_count) {
            throw std::runtime_error{
                where + "wrong number of columns"
            };
        }

        // example is going to go out of scope, so we might as well move it
        //   instead of copying all the values
        data.push_back(std::move(example));
    }

    // bad() for if something when wrong with stream like I/O failure
    // or we stopped reading before getting to the end of the file
    if (input.bad() || !input.eof()) {
        throw std::runtime_error{"could not read CSV stream"};
    }

    if (data.empty()) {
        throw std::runtime_error{"CSV contains no rows"};
    }

    return data; // we could get NRVO
}

} // namespace rahml