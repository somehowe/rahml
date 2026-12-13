export module rahml;

import <memory>; // for shared ptrs
import <random>;
import <vector>;
import <utility>;
import <cstddef>;
import <span>;
import <istream>;
import <ostream>;
import <cmath>;
import <stdexcept>;
import <string>;

struct Node;

export namespace rahml {

template <typename Function>
double central_difference(const Function &f, double x) {
    constexpr double h = 1e-5;
    // note: central difference has a better error than the regular difference
    // formula: https://www.youtube.com/watch?v=56WUlMEeAuA&t=1785s
    // there is some cool small o notation stuff
    return (f(x + h) - f(x - h)) / (2.0 * h);
}

// information about one node that we want to display
struct TraceNode {
    std::string op;
    double data;
    double grad;
    bool tracks_grad;
    std::vector<std::size_t> inputs; // we will just use ID's
};

// we will use the strategy pattern and have different graph renders like 
// text and also graphViz
class GraphRenderer {
public:
    virtual ~GraphRenderer() = default;

    virtual void render(std::ostream &out,
                        std::span<const TraceNode> nodes) const = 0;
};

class TextRenderer final : public GraphRenderer {
public:
    void render(std::ostream &out,
                std::span<const TraceNode> nodes) const override;
};

class DotRenderer final : public GraphRenderer {
public:
    void render(std::ostream &out,
                std::span<const TraceNode> nodes) const override;
};

class Value {
    // we need access to the actual pointers so we can know if it is the same
    //   parameter, so we can give only unique parameters bac
    friend class Sequential;
    std::shared_ptr<Node> node; // multiple could point, Ex:
    /*
    z = x * y; 
    f = y + x;
    z points at x and y and so does f, thus we must use shared ptrs so
    that they don't get double deleted
    */
    Value(std::shared_ptr<Node> node);
public:
    explicit Value(double data);

    // if we have a constant there is absolutely no need to calc gradient
    // static means function belongs to class without and instance of it
    static Value constant(double data);
    bool requires_grad() const; // do we compute grads for it
    Value detach() const;

    double data() const;
    double grad() const;
    bool is_leaf() const; // as we need to know to make sure we don't update
    // a non-leaf because that would throw exception
    void set_data(double new_data);
    void zero_grad();

    void backward();
    void trace(std::ostream &out,
           const GraphRenderer &renderer = TextRenderer{}) const;

    Value operator+(const Value &other) const;
    Value operator+(double number) const;
    Value operator-() const;
    Value operator-(const Value &other) const;
    Value operator-(double number) const;
    Value operator*(const Value &other) const;
    Value operator*(double number) const;
    Value operator/(const Value &other) const;
    Value operator/(double number) const;
    Value tanh() const;
    Value relu() const;
};

Value operator+(double number, const Value &value);
Value operator-(double number, const Value &value);
Value operator*(double number, const Value &value);
Value operator/(double number, const Value &value);

class Module {
protected:
    Module() = default; // b/c implicity called when children constructed
    // don't allow people to create layers that could share all the weight nodes 
    Module(const Module&) = delete;
    Module &operator=(const Module&) = delete;

    // moving fine though because then we would transfer ownership of neurons
    Module(Module&&) = default;
    Module &operator=(Module&&) = default;
public:
    virtual ~Module() = default;
    virtual std::vector<Value> forward(const std::vector<Value> &inputs) = 0;
    virtual std::vector<Value> parameters() const = 0;
};

// verify autograd engine calculating derivatives correctly
template <typename Function>
bool check_gradients(Module &model, const Function &evaluate,
                     double tolerance = 1e-5) {
    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        throw std::invalid_argument{"Invalid gradient tolerance"};
    }

    auto parameters = model.parameters();

    // each paramater must require a grad (so it can be updated), and be a leaf
    // set all grads to 0
    for (Value &p : parameters) {
        if (!p.is_leaf() || !p.requires_grad()) {
            throw std::invalid_argument{
                "Expected a tracked leaf parameter"
            };
        }
        p.zero_grad();
    }

    // evaluate should return a value
    // one backward pass gives us all the gradients
    evaluate().backward();

    struct Restore {
        Value &parameter;
        double original;

        // RAII, if client maybe produces a layer that throws we will 
        // get it back to correct value
        ~Restore() {
            parameter.set_data(original);
        }
    };

    for (Value &p : parameters) {
        Restore guard{p, p.data()};

        // analytical derivative instead of numerical, using chain rule
        const double analytic = p.grad();

        // central difference will use this, it will give the p a new value
        // that is slightly bigger or smaller and then we evaluate with that
        auto at = [&](double value) {
            p.set_data(value);
            return evaluate().data();
        };

        const double numeric = central_difference(at, guard.original);

        // both derivatives should be finite and should be under tolerance
        if (!std::isfinite(analytic) || !std::isfinite(numeric) ||
            std::abs(analytic - numeric) > tolerance) {
            return false;
        }
    }

    return true;
}

// save and load the weights and biases of our model
void save_weights(const Module &model, std::ostream &output);
void load_weights(Module &model, std::istream &input);

class Linear final : public Module {
    // start weights randomly so they can learn different features, they will
    // get different feedback right away
    struct Neuron {
        std::vector<Value> weights;
        Value bias{0.0};
    };
    std::vector<Neuron> neurons_;
public:
    Linear(int input_count, int output_count, std::mt19937 &rng);
    // forward borrows vector of inputs, 
    //   creates prediction and gives it as vector of outputs
    std::vector<Value> forward(const std::vector<Value> &inputs) override;
    // get all the parameters as a list including weights and biases
    // note: even with const though we will still be able to change weights
    //       since it is one level deeper essentially
    std::vector<Value> parameters() const override;
};

// our non-linear function
class Tanh final : public Module {
public:
    std::vector<Value> forward(const std::vector<Value>& inputs) override;
    // there are no parameters
    std::vector<Value> parameters() const override { return {}; }
};

class ReLU final : public Module {
public:
    std::vector<Value> forward(const std::vector<Value>& inputs) override;

    // like tanh, ReLU doesn't have any weights or biases
    std::vector<Value> parameters() const override { return {}; }
};

// lets us treat a sequence of layers as one
// note: that a sequential can actually contain another sequential
class Sequential final : public Module {
    std::vector<std::unique_ptr<Module>> layers_;

public:
    // ex. model.emplace<rahml::Linear>(2, 3, rng);
    // it can take arbitrary layer and arbitrary number of arguments
    template <typename Layer, typename... Args>
    Layer& emplace(Args&&... args) {
        // perfect forwarding, passes on the l/rvalue type to Layer
        auto layer = std::make_unique<Layer>(std::forward<Args>(args)...);
        Layer &added = *layer;
        layers_.push_back(std::move(layer));
        return added;
    }

    std::vector<Value> forward(const std::vector<Value>& inputs) override;
    std::vector<Value> parameters() const override;
};

// How bad is our prediction?
class Loss {
public:
    virtual ~Loss() = default;
    virtual Value evaluate(const std::vector<Value> &predictions,
                           const std::vector<double> &targets) const = 0;
};

class MeanSquaredError final : public Loss {
public:
    Value evaluate(const std::vector<Value> &predictions,
                           const std::vector<double> &targets) const override;
};

// How should we update our weights?
class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void zero_grad() = 0;
    virtual void step() = 0;
};

class SGD final : public Optimizer {
    std::vector<Value> parameters_;
    double learning_rate_;

public:
    SGD(std::vector<Value> parameters, double learning_rate);
    void zero_grad() override;
    void step() override;
};

class MomentumSGD final : public Optimizer {
    std::vector<Value> parameters_;
    // each weight and bias has its own velocity
    std::vector<double> velocity_; // we are never going to 
    // call backward so we don't do vector of values

    double learning_rate_;
    double momentum_;

public:
    MomentumSGD(std::vector<Value> parameters, double learning_rate,
                double momentum = 0.9);

    void zero_grad() override;
    void step() override;

    double velocity(std::size_t i) const {
        return velocity_.at(i);
    }
};

// vector because we could have n inputs to n targets, we don't know
struct Example {
    std::vector<double> inputs;
    std::vector<double> targets;
};

// first input_count numbers are our inputs and the rest
// are what we want our model to predict
std::vector<Example> load_csv(std::istream &input,
                              std::size_t input_count,
                              std::size_t target_count);

class Trainer {
    Module &model_; // ex. sequential, it helps us make predictions
    const Loss &loss_; // measures prediction error
    Optimizer &optimizer_; // update parameters

    double train_batch_view(std::span<const Example> batch);
public:
    Trainer(Module &model, Loss &loss, Optimizer &optimizer)
        : model_{model}, loss_{loss}, optimizer_{optimizer} {}

    double train_batch(const std::vector<Example> &batch);
    double train_epoch(std::vector<Example> &data, std::size_t batch_size,
                       std::mt19937 &rng);
};

}

