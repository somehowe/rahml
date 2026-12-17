import rahml;
import <cassert>;
import <iostream>;
import <cmath>;
import <random>;
import <stdexcept>;
import <vector>;
import <algorithm>;
import <sstream>;
import <string>;

using rahml::Value;

class RecordingBias final : public rahml::Module {
public:
    Value bias{0.0};
    std::vector<double> seen;

    std::vector<Value> forward(const std::vector<Value>& inputs) override {
        seen.push_back(inputs.at(0).data());
        return {bias};
    }

    std::vector<Value> parameters() const override {
        return {bias};
    }
};

// test the shared weight case
class Scale final : public rahml::Module {
    Value factor_;

public:
    // we copy this over because we want to keep alive the node by adding one
    // more to the shared pointer.
    explicit Scale(const Value& factor) : factor_{factor} {}

    std::vector<Value> forward(const std::vector<Value>& inputs) override {
        std::vector<Value> outputs;
        for (const Value& x : inputs) {
            outputs.push_back(x * factor_);
        }
        return outputs;
    }

    std::vector<Value> parameters() const override { return {factor_}; }
};

int main() {
    Value a{3.0};
    Value b{2.0};
    assert(a.data() == 3.0);
    assert(a.grad() == 0.0);
    assert(b.data() == 2.0);
    assert(b.grad() == 0.0);
    Value c = a + b;
    assert(c.data() == 5.0);
    assert(c.grad() == 0.0);
    const Value d = a + (a + b);
    assert(d.data() == 8.0);
    assert(d.grad() == 0.0);
    c = d + a;
    assert(c.data() == 11.0);
    assert(c.grad() == 0.0);
    assert((a + a).data() == 6.0);
    // test backward() method
    Value left{4.0};
    Value right{1.0};
    Value total = left + right;
    total.backward();
    assert(left.grad() == 1.0 && right.grad() == 1.0);
    // make sure that grads accumulate
    Value input{4.0};
    Value twice = input + input;
    twice.backward();
    assert(input.grad() == 2.0);
    // make sure that the order the grads are being distributed is right
    Value source{3.0};
    Value branch = source + source;
    Value loss = (branch + source) + branch;
    loss.backward();
    assert(source.grad() == 5.0);
    // repeat the call again (reset to 0's and go through the whole thing again)
    loss.backward();
    assert(source.grad() == 5.0);

    // let's test mult now
    {
        Value x{4.0};
        Value y{-2.0};
        Value prod = x * y;
        assert(prod.data() == -8.0);
        assert(prod.grad() == 0.0);
        prod.backward();
        assert(prod.grad() == 1.0);
        assert(x.grad() == -2.0);
        assert(y.grad() == 4.0);
    }
    // repeated input, make sure we are adding to the gradients
    {
        Value x{3.0};
        Value sqr = x * x;
        assert(sqr.data() == 9.0);
        sqr.backward();
        assert(x.grad() == 6.0); // derivative of x^2 = 2x = 2 * 3
    }
    // zero case
    {
        Value x{0.0};
        Value y{-2.0};
        Value prod = x * y;
        assert(prod.data() == 0.0);
        assert(prod.grad() == 0.0);
        prod.backward();
        assert(prod.grad() == 1.0);
        assert(x.grad() == -2.0);
        assert(y.grad() == 0.0);
    }
    // Nov. 20 goal that we had
    {
        Value x{2.0};
        Value y{3.0};
        Value result = (x + y) * y;
        assert(result.data() == 15.0); // 2 + 3 = 5 * 3 = 15
        result.backward();
        // y*x + y^2
        assert(x.grad() == 3.0); // dr/dx = y
        assert(y.grad() == 8.0); // dr/dy = x + 2y = 2 + 6 = 8
        // repeat to make sure grads replaced
        result.backward();
        assert(x.grad() == 3.0);
        assert(y.grad() == 8.0);
    }
    // make sure collection still working and that we basically
    //   calculate gradients at shared node before passing to inputs 
    {
        Value x{2.0};
        Value y = x * x;
        Value result = y * x + y;
        assert(result.data() == 12.0);
        result.backward();
        assert(y.grad() == 3.0); // dr/dy = x + 1
        assert(x.grad() == 16.0); // res = y * x + y = x^3 + x^2 = 3x^2 + 2x
    }

    // now we test negation and subtraction
    // negating reverse the gradient
    {
        const Value x{3.0};
        Value result = -x;
        assert(result.data() == -3.0);
        result.backward();
        assert(x.grad() == -1.0);
    }
    // Subtraction will give negative sign for derivative
    {
        Value x{5.0};
        const Value y{2.0};
        Value result = x - y;
        assert(result.data() == 3.0);
        result.backward();
        assert(x.grad() == 1.0);
        assert(y.grad() == -1.0);
    }
    // Contributions cancel when both are same node (1 - 1 = 0)
    {
        Value x{4.0};
        Value result = x - x;
        assert(result.data() == 0.0);
        result.backward();
        assert(x.grad() == 0.0);
    }
    // Case where negation and subtraction combined
    {
        Value x{3.0};
        Value y{1.0};
        // -3 * (3 - 1) = -3 * 2 = -6
        // -x^2 + xy
        // ∂r/∂x = -2x + y = -6 + 1 = -5
        // ∂r/∂y = x = 3.0
        Value result = (-x) * (x - y);
        assert(result.data() == -6.0);
        result.backward();
        assert(x.grad() == -5.0);
        assert(y.grad() == 3.0);
    }
    // test division
    {
        Value x{8.0};
        Value y{2.0};
        Value result = x / y;
        assert(result.data() == 4.0);
        result.backward();
        assert(x.grad() == 0.5);
        assert(y.grad() == -2.0);
    }
    // fraction case
    {
        Value x{1.5};
        Value y{0.5};
        Value result = x / y;

        assert(result.data() == 3.0);
        result.backward();
        assert(x.grad() == 2.0);
        assert(y.grad() == -6.0);
    }

    // dividing by self
    {
        Value x{4.0};
        Value result = x / x;

        assert(result.data() == 1.0);
        result.backward();
        assert(x.grad() == 0.0);
    }

    // make sure it adds both contributions when multiplying (accumulation)
    {
        Value x{8.0};
        Value y{2.0};
        Value r = x / y;
        Value result = r * r;

        assert(result.data() == 16.0);
        result.backward();
        assert(r.grad() == 8.0);
        assert(x.grad() == 4.0);
        assert(y.grad() == -16.0);
    }
    // now we test tanh:
    constexpr double tolerance = 1e-3;

    // At zero, tanh outputs zero and has derivative one.
    {
        Value x{0.0};
        Value y = x.tanh();

        assert(std::abs(y.data()) < tolerance);
        y.backward();
        assert(std::abs(x.grad() - 1.0) < tolerance);
    }

    // check a negative input.
    {
        Value x{-1.0};
        Value y = x.tanh();

        assert(std::abs(y.data() + 0.7616) < tolerance);
        y.backward();
        assert(std::abs(x.grad() - 0.4200) < tolerance);
    }

    // accumulate contributions through y and directly through x.
    {
        const Value x{1.0};
        Value y = x.tanh();

        assert(std::abs(y.data() - 0.7616) < tolerance);
        y.backward();
        assert(std::abs(x.grad() - 0.4200) < tolerance);

        Value result = y + y + x;
        result.backward();

        assert(y.grad() == 2.0);
        assert(std::abs(x.grad() - 1.8399) < tolerance);

        // repeating replaces the previous gradients
        result.backward();
        assert(std::abs(x.grad() - 1.8399) < tolerance);
    }
    // now test relu:

    // negative ReLU contributes nothing
    {
        Value x{-2.0};
        Value y = x.relu();

        assert(y.data() == 0.0);
        y.backward();
        assert(x.grad() == 0.0);

        Value result = y + x;
        result.backward();
        assert(x.grad() == 1.0);
    }

    // we will choose our derivative at zero to be zero
    {
        Value x{0.0};
        Value y = x.relu();

        assert(y.data() == 0.0);
        y.backward();
        assert(x.grad() == 0.0);
    }

    // Positive inputs case
    {
        const Value x{3.0};
        Value y = x.relu();

        assert(y.data() == 3.0);
        y.backward();
        assert(x.grad() == 1.0);

        Value result = y + y + x;
        result.backward();

        assert(y.grad() == 2.0);
        assert(x.grad() == 3.0);
    }
    // get all the operators to work with numeric numbers

    // addition with a regular number works on either side
    {
        const Value x{3.0};

        Value right = x + 2.0;
        assert(right.data() == 5.0);
        right.backward();
        assert(x.grad() == 1.0);

        Value left = 2.0 + x;
        assert(left.data() == 5.0);
        left.backward();
        assert(x.grad() == 1.0);
    }

    // subtraction
    {
        const Value x{3.0};

        Value right = x - 2.0;
        assert(right.data() == 1.0);
        right.backward();
        assert(x.grad() == 1.0);

        Value left = 2.0 - x;
        assert(left.data() == -1.0);
        left.backward();
        assert(x.grad() == -1.0);
    }

    // multiplication
    {
        const Value x{3.0};
        Value result = 2.0 * x + x * 2.0;

        assert(result.data() == 12.0);
        result.backward();
        assert(x.grad() == 4.0);
    }

    // division
    {
        const Value x{4.0};
        Value result = x / 2.0 + 2.0 / x;

        assert(result.data() == 2.5);
        result.backward();
        assert(x.grad() == 0.375);
    }
    // make sure set_data method works right 
    // and doesn't create a new node
    {
        Value x{2.0};
        Value alias = x;
        (x * x).backward();
        assert(x.grad() == 4.0);
        assert(alias.grad() == 4.0);
        x.set_data(3.0);
        assert(alias.data() == 3.0);
        x.zero_grad();
        assert(alias.grad() == 0.0);
        assert(x.data() == 3.0);
        (x * x).backward();
        assert(x.grad() == 6.0);
    }

    // test to make sure the exception does get thrown
    {
        Value x{2.0};
        Value square = x * x; // we shouldn't be able to modify this value
        try {
            square.set_data(10.0);
            assert(false && "Updating operation result should throw");
        } catch (const std::logic_error&) {
            assert(square.data() == 4.0);
        }
    }

    // testing the numeric derivative
    {
        auto f = [](auto x) { return x * x + x; };

        Value x{2.0};
        f(x).backward();

        double estimate = rahml::central_difference(f, 2.0);
        assert(std::abs(estimate - 5.0) < 1e-6);
        // make sure it aligns with x.grad:
        assert(std::abs(x.grad() - estimate) < 1e-6);
    }

    {
        std::mt19937 rng{42};
        // takes in 2 inputs and produes one output
        rahml::Linear layer{2, 1, rng};
        rahml::Module &model = layer;
        auto p = model.parameters();
        assert(p.size() == 3); // including the bias
        p[0].set_data(4.0);
        p[1].set_data(-1.0);
        p[2].set_data(5.0);
        std::vector<Value> x{Value{2.0}, Value{3.0}};
        auto y = model.forward(x);
        assert(y.size() == 1);
        assert(y[0].data() == 10.0);
        y[0].backward();
        // y[0] = p[0] * Value{2.0} + p[1] * Value{3.0} + p[2]
        assert(p[0].grad() == 2.0);
        assert(p[1].grad() == 3.0);
        assert(p[2].grad() == 1.0);
        assert(x[0].grad() == 4.0);
        assert(x[1].grad() == -1.0);
        p[2].set_data(6.0);
        assert(model.forward(x)[0].data() == y[0].data() + 1);
        try {
            model.forward({Value{2.0}}); // only one input
            assert(false && "Linear should reject a missing input");
        } catch (const std::invalid_argument&) {
            // expected
        }
    }
    // try two neurons as well
    {
        std::mt19937 rng{42};
        rahml::Linear layer{3, 2, rng};
        auto p = layer.parameters();

        // Each neuron contributes its three weights, then its bias.
        const std::vector<double> initial{1, 2, 3, 7, 4, 5, 6, 8};
        assert(p.size() == initial.size());
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i].set_data(initial[i]);
        }

        std::vector<Value> x{Value{2}, Value{3}, Value{-1}};
        auto y = layer.forward(x);
        assert(y.size() == 2);
        assert(y[0].data() == 12);
        assert(y[1].data() == 25);

        Value score = y[0] + 2.0 * y[1];
        assert(score.data() == 62);
        score.backward();

        const std::vector<double> expected{2, 3, -1, 1, 4, 6, -2, 2};
        for (std::size_t i = 0; i < p.size(); ++i) {
            assert(p[i].grad() == expected[i]);
        }

        assert(x[0].grad() == 9);
        assert(x[1].grad() == 12);
        assert(x[2].grad() == 15);
    }
    // test the tanh layer
    {
        rahml::Tanh activation;
        std::vector<Value> x{Value{0.0}, Value{1.0}};
        auto y = activation.forward(x);

        const double t = std::tanh(1.0);
        assert(activation.parameters().empty());
        assert(y.size() == 2);
        assert(y[0].data() == 0.0);
        assert(std::abs(y[1].data() - t) < 1e-9);

        (y[0] + 2.0 * y[1]).backward();
        assert(x[0].grad() == 1.0);
        // the derivative of tanh is 1 - tanh^2(x)
        assert(std::abs(x[1].grad() - 2.0 * (1.0 - t * t)) < 1e-9);
    }

    {
        std::mt19937 rng{42};
        rahml::Sequential model;

        auto& block = model.emplace<rahml::Sequential>();
        auto& first = block.emplace<rahml::Linear>(1, 1, rng);
        auto& activation = block.emplace<rahml::Tanh>();
        auto& last = model.emplace<rahml::Linear>(1, 1, rng);
        // 3 * tanh(2x - 1) + 4
        auto p = model.parameters();
        assert(p.size() == 4);
        p[0].set_data(2.0);   // first weight
        p[1].set_data(-1.0);  // first bias
        p[2].set_data(3.0);   // last weight
        p[3].set_data(4.0);   // last bias

        Value x{1.0};
        // do the old way
        auto manual = last.forward(activation.forward(first.forward({x})));
        // use our sequential
        auto y = model.forward({x});

        const double t = std::tanh(1.0); // output of activation since we do tanh(2 - 1)
        const double q = 1.0 - t * t; // slope of the activation

        // make sure we get the right end value
        assert(y.size() == 1);
        assert(std::abs(y[0].data() - manual[0].data()) < 1e-9);
        assert(std::abs(y[0].data() - (3.0 * t + 4.0)) < 1e-9);

        // make sure grads were right
        y[0].backward();
        assert(std::abs(x.grad() - 6.0 * q) < 1e-9);
        assert(std::abs(p[0].grad() - 3.0 * q) < 1e-9);
        assert(std::abs(p[1].grad() - 3.0 * q) < 1e-9);
        assert(std::abs(p[2].grad() - t) < 1e-9);
        assert(p[3].grad() == 1.0);
    }
    // test the shared weight case
    {
        Value a{3.0}, b{3.0};
        rahml::Sequential model;

        model.emplace<Scale>(a);
        auto& block = model.emplace<rahml::Sequential>();
        block.emplace<Scale>(a);
        block.emplace<Scale>(b);
        // x * a * a * b

        auto p = model.parameters();
        assert(p.size() == 2); // not 3 because a is the same in both

        p[0].set_data(4.0);
        assert(a.data() == 4.0 && b.data() == 3.0);
        p[1].set_data(5.0);
        assert(b.data() == 5.0);

        // 2 * a^2 * b
        auto y = model.forward({Value{2.0}});
        assert(y[0].data() == 160.0);
        y[0].backward();
        assert(a.grad() == 80.0 && b.grad() == 32.0);
    }
    // test loss function mse
    {
        rahml::MeanSquaredError mse;
        std::vector<Value> predictions{Value{2.0}, Value{4.0}};
        Value loss = mse.evaluate(predictions, {1.0, 1.0});

        assert(loss.data() == 5.0);
        loss.backward();
        assert(predictions[0].grad() == 1.0);
        assert(predictions[1].grad() == 3.0);
    }
    // test our optimizer
    {
        // one that isn't used in the loss calcuation
        // if optimizer doesn't clear old gradients then it will get updated
        Value w{2.0}, unused{3.0};
        rahml::SGD optimizer{{w, unused}, 0.1};

        (unused * unused).backward();
        assert(unused.grad() == 6.0);

        optimizer.zero_grad();
        (w * w).backward();
        // make sure that zero_grad actually zero'd the grad
        assert(w.grad() == 4.0 && unused.grad() == 0.0);

        optimizer.step();
        //  w.data() = w.data() - 0.1 * 4.0
        assert(std::abs(w.data() - 1.6) < 1e-9);
        assert(unused.data() == 3.0);
    }
    // check to make sure trainer works:
    {
        std::mt19937 rng{42};
        // y = mx + b
        rahml::Linear model{1, 1, rng};
        auto p = model.parameters();
        p[0].set_data(0.0);
        p[1].set_data(0.0);

        rahml::MeanSquaredError loss;
        rahml::SGD optimizer{p, 0.1};
        rahml::Trainer trainer{model, loss, optimizer};
        const std::vector<rahml::Example> batch{
            {{1.0}, {2.0}},
            {{3.0}, {4.0}}
        };

        // first is how much loss there was before the update
        const double first = trainer.train_batch(batch);
        assert(std::abs(first - 10.0) < 1e-9);
        assert(std::abs(p[0].data() - 1.4) < 1e-9);
        assert(std::abs(p[1].data() - 0.6) < 1e-9);

        const double second = trainer.train_batch(batch);
        assert(std::abs(second - 0.32) < 1e-9);
    }

    // test my epoch function
    {
        // the model only needs to learn one number
        RecordingBias model;
        rahml::MeanSquaredError loss;
        rahml::SGD optimizer{model.parameters(), 0.25};
        rahml::Trainer trainer{model, loss, optimizer};

        std::vector<rahml::Example> data{
            {{0.0}, {1.0}},
            {{1.0}, {1.0}},
            {{2.0}, {1.0}},
            {{3.0}, {1.0}},
            {{4.0}, {1.0}}
        };

        std::vector<double> expected_order{0, 1, 2, 3, 4};
        std::mt19937 expected_rng{42};
        std::shuffle(expected_order.begin(), expected_order.end(), expected_rng);

        std::mt19937 rng{42};
        const double epoch_loss = trainer.train_epoch(data, 2, rng);

        assert(model.seen == expected_order);
        // Every target is 1, so L(b) = (b - 1)^2 and its gradient is 2 * (b - 1).
        // SGD updates b to b - 0.25 * 2 * (b - 1), giving 0 -> 0.5 -> 0.75 -> 0.875.
        // With batch sizes 2, 2, 1, mean loss = (2*1 + 2*0.25 + 1*0.0625) / 5 = 0.5125.
        assert(std::abs(model.bias.data() - 0.875) < 1e-9);
        assert(std::abs(epoch_loss - 0.5125) < 1e-9);
    }
    // test loading examples from a CSV
    {
        // each example has 2 inputs and we want to predict
        // their sum and difference
        // \r should be considered whitespace, so it will get consumed
        std::istringstream csv{"1, 2, 3, -1\r\n4,5,9,-1"};
        const auto data = rahml::load_csv(csv, 2, 2);

        assert(data.size() == 2);

        // we need double parenthesis because we have a comma inside it
        assert((data[0].inputs == std::vector<double>{1, 2}));
        assert((data[0].targets == std::vector<double>{3, -1}));

        assert((data[1].inputs == std::vector<double>{4, 5}));
        assert((data[1].targets == std::vector<double>{9, -1}));
    }
    // make sure we reject invalid data and report the right row
    {
        for (const char *bad_row : {
            "oops,2",
            "3",
            "3,4,5",
            "3,4junk",
            "3,",
            "3,4,",
            "3,,4",
            "3 4",
            "3,1e999",
            ""
        }) {
            // first row is valid so the error should be on row 2
            std::istringstream csv{
                std::string{"1,2\n"} + bad_row + "\n"
            };

            try {
                rahml::load_csv(csv, 1, 1);
                assert(false && "Invalid CSV should throw");
            } catch (const std::runtime_error &error) {
                const std::string message{error.what()};
                assert(message.starts_with("CSV row 2:"));
            }
        }
    }
    // there wouldn't be anything to train on
    {
        std::istringstream csv{""};

        try {
            rahml::load_csv(csv, 1, 1);
            assert(false && "Empty CSV should throw");
        } catch (const std::runtime_error&) {
            // expected
        }
    }
    // invalid input count
    {
        std::istringstream csv{"1,2\n"};

        try {
            rahml::load_csv(csv, 0, 2);
            assert(false && "CSV should require at least one input");
        } catch (const std::invalid_argument&) {
            // expected
        }
    }
    // maybe, later we might want to predict something for new inputs (inference)
    {
        std::istringstream csv{"3.5\n-2.5\n"};
        const auto data = rahml::load_csv(csv, 1, 0);

        assert(data.size() == 2);
        assert(data[0].inputs[0] == 3.5);
        assert(data[1].inputs[0] == -2.5);
        assert(data[0].targets.empty());
        assert(data[1].targets.empty());
    }
    // make sure saving doesn't round our weights to 6 digits
    {
        std::mt19937 rng{42};
        rahml::Linear first{1, 1, rng};

        auto p = first.parameters();
        p[0].set_data(1.0 / 3.0);
        p[1].set_data(-0.25);

        std::ostringstream out;
        rahml::save_weights(first, out);

        // create a completely new model
        rahml::Linear second{1, 1, rng};

        std::istringstream in{out.str()};
        rahml::load_weights(second, in);

        auto q = second.parameters();

        // must be the same
        assert(q[0].data() == p[0].data());
        assert(q[1].data() == p[1].data());

        // y = (1/3) * 3 - 0.25 = 0.75
        assert(second.forward({Value{3.0}})[0].data() == 0.75);
    }
    // if we read 99 and then fail, w should still be 2
    // checking the strong exception guarantee
    {
        std::mt19937 rng{42};
        rahml::Linear model{1, 1, rng};

        auto p = model.parameters();
        p[0].set_data(2.0);
        p[1].set_data(1.0);

        for (const char *bad : {
            "rahml-v1 3\n99\n5\n6\n",
            "rahml-v1 2\n99\n",
            "rahml-v1 2\n99\noops\n",
            "rahml-v1 2\n99\n5junk\n",
            "rahml-v1 2\n99\n5\n6\n"
        }) {
            std::istringstream in{bad};

            try {
                rahml::load_weights(model, in);
                assert(false && "Invalid weights should throw");
            } catch (const std::runtime_error&) {
                // make sure neither parameter was changed
                assert(p[0].data() == 2.0);
                assert(p[1].data() == 1.0);
            }
        }
    }
    // a custom layer might accidentally return a computed
    // value as one of its parameters
    {
        Value w{2.0};

        rahml::Sequential model;
        model.emplace<Scale>(w);
        model.emplace<Scale>(w * w);

        std::istringstream in{"rahml-v1 2\n99\n5\n"};

        // the worry is that it would return w * w as a parameter which is not 
        // a leaf node so it cannot be updated. Our is_leaf check will block this
        try {
            rahml::load_weights(model, in);
            assert(false && "Cannot update an operation result");
        } catch (const std::logic_error&) {
            assert(w.data() == 2.0);
        }
    }
    // test the ReLU layer
    {
        rahml::ReLU activation;

        std::vector<Value> x{
            Value{-2.0}, Value{0.0}, Value{3.0}
        };

        auto y = activation.forward(x);

        assert(activation.parameters().empty());

        assert(y.size() == 3);
        assert(y[0].data() == 0.0);
        assert(y[1].data() == 0.0);
        assert(y[2].data() == 3.0);

        // we chose a slope of 0 at x = 0
        (y[0] + y[1] + 2.0 * y[2]).backward();

        assert(x[0].grad() == 0.0);
        assert(x[1].grad() == 0.0);
        assert(x[2].grad() == 2.0);
    }
    // test two steps of momentum SGD on w^2 + b^2
    {
        Value w{2.0}, b{-1.0};
        rahml::MomentumSGD optimizer{{w, b}, 0.1, 0.9};

        (w * w + b * b).backward();
        optimizer.step();

        // both velocities started at 0 so the first step is regular SGD
        assert(optimizer.velocity(0) == 4.0);
        assert(optimizer.velocity(1) == -2.0);

        assert(std::abs(w.data() - 1.6) < 1e-9);
        assert(std::abs(b.data() + 0.8) < 1e-9);

        optimizer.zero_grad();

        assert(w.grad() == 0.0 && b.grad() == 0.0);

        (w * w + b * b).backward();
        optimizer.step();

        // 0.9 * 4 + 3.2 = 6.8, so w = 1.6 - 0.68
        // 0.9 * (-2) - 1.6 = -3.4, so b = -0.8 + 0.34
        assert(std::abs(optimizer.velocity(0) - 6.8) < 1e-9);
        assert(std::abs(optimizer.velocity(1) + 3.4) < 1e-9);

        assert(std::abs(w.data() - 0.92) < 1e-9);
        assert(std::abs(b.data() + 0.46) < 1e-9);
        
        // test invalid momentum values
        for (double bad : {-0.1, 1.0}) {
            try {
                // these are both bad momentums
                rahml::MomentumSGD optimizer{{Value{2.0}}, 0.1, bad};
                assert(false && "Invalid momentum should throw");
            } catch (const std::invalid_argument&) {
                // expected
            }
        }
    }
    // we are going to be testing the constant
    {
        Value x{3.0};
        auto c = Value::constant(2.0);

        assert(x.requires_grad() && !c.requires_grad());
        assert(x.grad() == 0.0 && c.grad() == 0.0);

        (c * x).backward();

        assert(x.grad() == 2.0 && c.grad() == 0.0);

        // only constants went into this calculation
        auto fixed = (c + 1.0).tanh();

        // as neither would be needing grads to come down
        assert(!fixed.requires_grad());
        fixed.backward();
        assert(fixed.grad() == 0.0);
    }
    // test detach
    {
        Value x{3.0};
        auto frozen = x.detach();

        (frozen * x).backward();

        assert(x.grad() == 3.0);
        assert(frozen.grad() == 0.0);

        // both paths should contribute again
        (x * x).backward();

        assert(x.grad() == 6.0);

        // changing x shouldn't change the detached copy
        x.set_data(4.0);
        assert(frozen.data() == 3.0);
    }
    // check every weight and bias in a small network
    {
        std::mt19937 rng{42};

        // 1-2-1 model
        rahml::Sequential model;
        model.emplace<rahml::Linear>(1, 2, rng);
        model.emplace<rahml::Tanh>();
        model.emplace<rahml::Linear>(2, 1, rng);

        auto params = model.parameters();
        assert(params.size() == 7); // 4 + 3

        // stores snapshot of all 7 parameters before grad checking to verify 
        // the RAII guard gets them back later
        std::vector<double> before;

        for (const Value &p : params) {
            before.push_back(p.data());
        }

        // checks to make sure it is the same as before
        auto check_weights = [&] {
            for (std::size_t i = 0; i < params.size(); ++i) {
                assert(params[i].data() == before[i]);
            }
        };

        int calls = 0;

        // squared error of the model for one training example
        auto objective = [&] {
            ++calls;

            auto y = model.forward({Value::constant(0.75)});
            auto error = y[0] - 0.5;

            return error * error;
        };

        // it will be going through the objective and doing numerical diff on 
        // that and then comparing with using just regular backward on the model
        bool ok = rahml::check_gradients(model, objective);

        // we call objective once to calculate loss plus 7 * 2 for numerical
        assert(ok && calls == 15);
        check_weights(); // should be same as before

        // detach gives a gradient of 0 but the numerical slope is 1
        auto wrong = [&] {
            return params.back().detach();
        };

        ok = rahml::check_gradients(model, wrong);

        assert(!ok);
        check_weights();

        // throw while the fourth parameter is changed
        // want to see if RAII cleans up wieghts correctly
        auto failing = [&] {
            if (params[3].data() != before[3]) {
                throw std::runtime_error{"Failed during gradient check"};
            }

            return objective();
        };

        try {
            rahml::check_gradients(model, failing);
            assert(false && "Expected gradient check to throw");
        } catch (const std::runtime_error&) {
            // expected
        }

        check_weights();
    }

    // a shared node should be printed once but keep both input edges
    {
        Value x{3.0};
        // z = x^2 + x^2
        auto a = x * x;
        auto z = a + a;

        z.backward();

        std::ostringstream text;
        z.trace(text);

        assert(text.str() ==
            "#0 leaf data=3 grad=12\n"
            "#1 mul data=9 grad=2 <- #0 #0\n"
            "#2 add data=18 grad=1 <- #1 #1\n");

        // string buffer in memory
        std::ostringstream dot;
        z.trace(dot, rahml::DotRenderer{});

        const auto graph = dot.str();

        assert(graph.starts_with("digraph ComputationGraph {\n"));
        assert(graph.ends_with("}\n"));

        // make sure it generated these things, npos for no position found
        assert(graph.find("n0 -> n1 [label=\"left\"];")
               != std::string::npos);

        assert(graph.find("n0 -> n1 [label=\"right\"];")
               != std::string::npos);

        assert(graph.find("n1 -> n2 [label=\"left\"];")
               != std::string::npos);

        assert(graph.find("n1 -> n2 [label=\"right\"];")
               != std::string::npos);

        assert(x.grad() == 12.0 && a.grad() == 2.0);
    }
}