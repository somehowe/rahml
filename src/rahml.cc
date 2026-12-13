export module rahml;

import <memory>; // for shared ptrs
import <random>;
import <vector>;
import <utility>;
import <cstddef>;
import <span>;
import <istream>;
import <ostream>;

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

