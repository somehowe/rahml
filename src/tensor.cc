export module rahml.tensor;

export import <new>;
import <array>;
import <concepts>;
import <cstddef>;
import <span>;
import <stdexcept>;
import <vector>;
import <memory>;
import <utility>;
import <unordered_set>;
import <cmath>;
import <limits>;

export namespace rahml::tensor {

// restrict T to floating-point types (concept)
template <std::floating_point T, std::size_t NumDim>
class Tensor {
public:
    using Shape = std::array<std::size_t, NumDim>;

private:
    Shape shape_;
    std::vector<T> data_;

    // convert the coordinates into one index in data_
    std::size_t offset(const Shape &index) const {
        std::size_t pos = 0;

        for (std::size_t i = 0; i < NumDim; ++i) {
            if (index[i] >= shape_[i]) {
                throw std::out_of_range{
                    "tensor index out of range"
                };
            }

            // Example: shape_ = {3, 5, 6}, index = {2, 3, 4}
            // ((0 * 3 + 2) * 5 + 3) * 6 + 4 = 82
            // 2 * 5 * 6 skips two entire layers,
            // 3 * 6 skips three additional rows,
            // and +4 moves four columns to the right.
            pos = pos * shape_[i] + index[i];
        }

        return pos;
    }

public:
    // make sure shape each element greater than 0 and not too big
    // and then resize our data_ vector to hold all of this
    explicit Tensor(Shape shape) : shape_{shape} {
        std::size_t count = 1; // size 1 if just a scalar

        for (auto dim : shape_) {
            if (dim == 0) {
                throw std::invalid_argument{
                    "empty tensor dimension"
                };
            }

            // dim * count should not be greater than the max size a vector
            //   can hold. We divide to prevent overflow
            if (dim > data_.max_size() / count) {
                throw std::length_error{"tensor too large"};
            }

            count *= dim;
        }

        data_.resize(count);
    }

    const Shape &shape() const {
        return shape_;
    }

    std::size_t numel() const {
        return data_.size();
    }

    // return a non-owning view of the underlying vector mainly allowing for
    // reading. Span instead of reference because we don't want them to be
    // able to push_back, we want to keep our invariant (right size)
    std::span<T> values() {
        return data_;
    }

    // same as above except when called on constant tensor, we won't let them
    // modify it
    std::span<const T> values() const {
        return data_;
    }

    // integral = integer type as these are going to be the coordinates of the
    // data we want to access. The number of coordinates should be same
    // as the number of dimensions
    template <std::integral... Index>
        requires (sizeof...(Index) == NumDim)
    T &operator()(Index... index) {
        // we need to convert it into the right place for our 1d array
        return data_.at(offset({
            static_cast<std::size_t>(index)...
        }));
    }

    // same thing but for when the vector is const and client can't modify
    template <std::integral... Index>
        requires (sizeof...(Index) == NumDim)
    const T &operator()(Index... index) const {
        return data_.at(offset({
            static_cast<std::size_t>(index)...
        }));
    }

    // multiply corresponding elements (Hadamard product)
    // The injected class name Tensor refers to 
    // Tensor<T, NumDim> (the current instance),
    Tensor operator*(const Tensor &other) const {
        if (shape_ != other.shape_) {
            throw std::invalid_argument{
                "tensor shapes must match"
            };
        }

        Tensor result{shape_};

        for (std::size_t i = 0; i < numel(); ++i) {
            result.data_[i] = data_[i] * other.data_[i];
        }

        return result;
    }

    // Add corresponding elements directly to the current tensor.
    // Used to accumulate gradients during backpropagation.
    Tensor &operator+=(const Tensor &other) {
        if (shape_ != other.shape_) {
            throw std::invalid_argument{
                "tensor shapes must match"
            };
        }

        for (std::size_t i = 0; i < numel(); ++i) {
            data_[i] += other.data_[i];
        }

        return *this; // allows chaining like a += b += c
    }

    // add up all the elements to get a scalar
    // a tensor will let us attach computation graph info
    Tensor<T, 0> sum() const {
        T total{}; // initialize to 0

        for (T value : data_) {
            total += value;
        }

        Tensor<T, 0> result{{}}; // 0 dimensions so empty shape
        result() = total;

        return result;
    }

    // (m x k) times (k x n) gives (m x n)
    Tensor matmul(const Tensor &other) const requires (NumDim == 2) {
        if (shape_[1] != other.shape_[0]) {
            throw std::invalid_argument{
                "matmul dimensions must match"
            };
        }

        Tensor result{{shape_[0], other.shape_[1]}};

        // our very slow n^3 matmul, maybe openBLAS later
        for (std::size_t i = 0; i < shape_[0]; ++i) {
            for (std::size_t j = 0; j < other.shape_[1]; ++j) {
                T total{};

                for (std::size_t k = 0; k < shape_[1]; ++k) {
                    total += (*this)(i, k) * other(k, j);
                }

                result(i, j) = total;
            }
        }

        return result;
    }

    // exchange the rows and columns of a matrix
    Tensor transpose() const requires (NumDim == 2) {
        Tensor result{{shape_[1], shape_[0]}};

        for (std::size_t i = 0; i < shape_[0]; ++i) {
            for (std::size_t j = 0; j < shape_[1]; ++j) {
                result(j, i) = (*this)(i, j);
            }
        }

        return result;
    }

};

} // namespace rahml::tensor

// internal implementation details
namespace rahml::tensor::detail {

// doesn't need to know template parameters
struct Node {
    virtual ~Node() = default;
    virtual void zero_grad() = 0;
    virtual void backward_step() = 0;
    // returns pointers to the nodes that were used to create
    // the current node
    virtual std::vector<Node *> inputs() const = 0;

    // push on the dependencies first, so that when we use this to run backprop
    // it goes in the right order (after reversing it)
    // wouldn't be possible if node was templated. 
    void collect(std::unordered_set<Node *> &seen,
                 std::vector<Node *> &order) {
        if (!seen.insert(this).second) return;

        for (auto input : inputs()) {
            input->collect(seen, order);
        }

        order.push_back(this); // don't push back until all kids got on
    }
};

template <std::floating_point T, std::size_t N>
struct TensorNode : Node { // still abstract
    Tensor<T, N> data;
    Tensor<T, N> grad;

    // move value to data and use Tensor constructor with the shape
    // from value to create that Tensor
    explicit TensorNode(Tensor<T, N> value)
        : data{std::move(value)}, grad{data.shape()} {}

    void zero_grad() override {
        for (T &g : grad.values()) {
            g = T{}; // to 0
        }
    }
};

// starting point in the computation graph like a weight or bias or input
// tensor
template <std::floating_point T, std::size_t N>
struct TensorLeafNode final : TensorNode<T, N> {
    // inherit the ctor from the base class (tensorNode)
    using TensorNode<T, N>::TensorNode;

    // nothing was used to create it
    std::vector<Node *> inputs() const override {
        return {};
    }

    // recieves gradients but has no where to propogate them
    void backward_step() override {}
};

// Now elementwise multiplication for tensors
template <std::floating_point T, std::size_t N>
struct MulNode final : TensorNode<T, N> {
    using Ptr = std::shared_ptr<TensorNode<T, N>>;

    Ptr left, right; // the TensorNodes that created it

    MulNode(Ptr a, Ptr b)
        : TensorNode<T, N>{a->data * b->data},
          left{a}, right{b} {}

    // the nodes that were used to create it
    std::vector<Node *> inputs() const override {
        return {left.get(), right.get()};
    }

    void backward_step() override {
        // z = left * right (elementwise multiplication)
        // this->grad holds the incoming gradient dL/dz

        // Apply the chain rule:
        // dL/dleft  = dL/dz * right
        // dL/dright = dL/dz * left

        // Use += because both inputs could refer to the same node.
        // For example, if z = x * x, both contributions must accumulate
        // to give dL/dx = 2x * dL/dz.
        left->grad += right->data * this->grad;
        right->grad += left->data * this->grad;
    }
};

// like sum of [2, 2, 3] to have 7
template <std::floating_point T, std::size_t N>
struct SumNode final : TensorNode<T, 0> {
    using Ptr = std::shared_ptr<TensorNode<T, N>>;

    Ptr input;

    // use our sum function to add up the tensor
    // explicit prevents implicit conversion from Ptr to SumNode
    explicit SumNode(Ptr x)
        : TensorNode<T, 0>{x->data.sum()}, input{x} {}

    std::vector<Node *> inputs() const override {
        return {input.get()};
    }

    void backward_step() override {
        // derivative of anything by itself is just 1, so we just multiply
        // it by what this class has for its gradient b/c of chain rule
        for (T &g : input->grad.values()) {
            g += this->grad();
        }
    }
};

// matrix multiplication Y = XW
// must be of rank 2 because matmul only works matrices
template <std::floating_point T>
struct MatMulNode final : TensorNode<T, 2> {
    using Ptr = std::shared_ptr<TensorNode<T, 2>>;

    Ptr left, right;

    MatMulNode(Ptr a, Ptr b)
        : TensorNode<T, 2>{a->data.matmul(b->data)},
          left{a}, right{b} {}

    std::vector<Node *> inputs() const override {
        return {left.get(), right.get()};
    }

    void backward_step() override {
        // Y = XW and g is dL/dY
        const auto &g = this->grad;
        // we transpose because we want it for just one input for that row

        // dL/dX = g @ W transpose
        left->grad += g.matmul(right->data.transpose());

        // dL/dW = X transpose @ g
        right->grad += left->data.transpose().matmul(g);
    }
};

// add the same bias vector to every row of a matrix
// again only T and not N b/c we expect N = 2
template <std::floating_point T>
struct BiasNode final : TensorNode<T, 2> {
    using Matrix = std::shared_ptr<TensorNode<T, 2>>;
    using Vector = std::shared_ptr<TensorNode<T, 1>>;

    Matrix input;
    Vector bias;

    // forwards the data onto TensorNode to put into our data and grad
    BiasNode(Matrix x, Vector b)
        : TensorNode<T, 2>{x->data}, input{x}, bias{b} {

        const auto [rows, cols] = this->data.shape();

        // broadcasting the b node to dim 2 basically
        // Y = WX + b
        // each output neuron should have one bias
        if (bias->data.numel() != cols) {
            throw std::invalid_argument{
                "expected one bias per column"
            };
        }

        // add the bias to each training example
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                this->data(i, j) += bias->data(j);
            }
        }
    }

    std::vector<Node *> inputs() const override {
        return {input.get(), bias.get()};
    }

    void backward_step() override {
        // derivative of x + b with respect to x is 1 so we just use chain
        // rule
        input->grad += this->grad;

        // every row used the same bias, so add up each column
        const auto [rows, cols] = this->grad.shape();

        // the bias contributes to multiple
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                bias->grad(j) += this->grad(i, j);
            }
        }
    }
};

// apply tanh independently to every element
template <std::floating_point T, std::size_t N>
struct TanhNode final : TensorNode<T, N> {
    using Ptr = std::shared_ptr<TensorNode<T, N>>;

    Ptr input;

    explicit TanhNode(Ptr x)
        : TensorNode<T, N>{x->data}, input{x} {

        // calculate tanh for every entry in the tensor
        for (T &value : this->data.values()) {
            value = std::tanh(value);
        }
    }

    std::vector<Node *> inputs() const override {
        return {input.get()};
    }

    void backward_step() override {
        // auto will be a span, non-owning view
        const auto y = this->data.values();
        const auto g = this->grad.values();
        auto dx = input->grad.values();

        // derivative of tanh is 1 - tanh^2
        // dL/dx = dL/dy * (1 - y^2)
        for (std::size_t i = 0; i < y.size(); ++i) {
            dx[i] += g[i] * (T{1} - y[i] * y[i]);
        }
    }
};

// converts words into vectors that the neural net can understand
template <std::floating_point T>
struct EmbeddingNode final : TensorNode<T, 2> {
    using Ptr = std::shared_ptr<TensorNode<T, 2>>;

    Ptr table; // embedding table
    std::vector<std::size_t> ids; // word Ids

    // take sequence of word ids, retrieve embeddings, and combine into matrix
    static Tensor<T, 2> lookup(const Tensor<T, 2> &weights, // embedding
                               std::span<const std::size_t> words, // ids
                               std::size_t context) { // # of words/training ex
        if (context == 0 || words.empty() || words.size() % context != 0) {
            throw std::invalid_argument{"expected complete contexts"};
        }

        // width is number of numbers used to represent a word
        const auto width = weights.shape()[1];
        // width * context can't be too big as it will be the width of one
        // row
        if (context > std::numeric_limits<std::size_t>::max() / width) {
            throw std::length_error{"context too wide"};
        }

        Tensor<T, 2> result{{words.size() / context, context * width}};

        for (std::size_t i = 0; i < words.size(); ++i) {
            for (std::size_t j = 0; j < width; ++j) {
                // transferring them over to this vector, which already
                // has the right shape
                result.values()[i * width + j] = weights(words[i], j);
            }
        }
        return result;
    }

    // copy word IDs because the caller could chang og data before backprop
    EmbeddingNode(Ptr w, std::span<const std::size_t> words,
                  std::size_t context)
        : TensorNode<T, 2>{lookup(w->data, words, context)},
          table{w}, ids{words.begin(), words.end()} {}

    std::vector<Node *> inputs() const override {
        return {table.get()};
    }

    void backward_step() override {
        const auto width = table->data.shape()[1];
        const auto g = this->grad.values();

        // just use chain rule no other operations done on it
        // we accumulate because one id could be use multiple times
        for (std::size_t i = 0; i < ids.size(); ++i) {
            for (std::size_t j = 0; j < width; ++j) {
                table->grad(ids[i], j) += g[i * width + j];
            }
        }
    }
};


// calculate the average cross-entropy loss of a batch
template <std::floating_point T>
struct CrossEntropyNode final : TensorNode<T, 0> {
    using Ptr = std::shared_ptr<TensorNode<T, 2>>;

    Ptr input; // to node containing the logits
    Tensor<T, 2> delta; // derivatives for each training example (b/c 
    // our base class is TensorNode<T, 0>)

    CrossEntropyNode(Ptr x, std::span<const std::size_t> targets)
        : TensorNode<T, 0>{Tensor<T, 0>{{}}},
          input{x}, delta{x->data.shape()} {

        const auto [rows, cols] = x->data.shape();

        // each training example should have one correct answer
        if (targets.size() != rows) {
            throw std::invalid_argument{
                "expected one target per row"
            };
        }

        T total{};

        for (std::size_t i = 0; i < rows; ++i) {
            const auto target = targets[i];

            if (target >= cols) {
                throw std::out_of_range{"invalid target"};
            }

            // get the scores and derivatives for this example
            const auto row = x->data.values().subspan(i * cols, cols);
            auto d = delta.values().subspan(i * cols, cols);

            // find the highest score
            T peak = row[0];

            for (T score : row) {
                if (score > peak) peak = score;
            }

            // subtract the maximum to prevent overflow
            T sum{};

            for (std::size_t j = 0; j < cols; ++j) {
                d[j] = std::exp(row[j] - peak);
                sum += d[j];
            }

            // negative log probability of the correct word
            total += (peak - row[target]) + std::log(sum);

            // normalize to get probabilities
            for (T &p : d) p /= sum;

            // derivative of cross-entropy
            d[target] -= T{1};
        }

        this->data() = total / rows;
    }

    std::vector<Node *> inputs() const override {
        return {input.get()};
    }

    void backward_step() override {
        // divide by batch size since we averaged the losses
        const T scale = this->grad() / delta.shape()[0];

        auto dx = input->grad.values();

        for (std::size_t i = 0; i < dx.size(); ++i) {
            dx[i] += scale * delta.values()[i];
        }
    }
};

} // namespace rahml::tensor::detail



// This is the public way that the client can construct the 
// computation graph
export namespace rahml::tensor {

template <std::floating_point T, std::size_t N>
class Variable {
    // we might have to call a private ctor of a different variable
    // like Variable<float, 2> -> Variable<float, 0> for summing it
    // so we support arbitrary types
    template <std::floating_point, std::size_t>
    friend class Variable;

    // node with the type
    using TypedNode = detail::TensorNode<T, N>;
    using Leaf = detail::TensorLeafNode<T, N>;

    std::shared_ptr<TypedNode> node_; // contains actuall data and grads

    // used internally when we already have a node like MulNode or sumNode
    explicit Variable(std::shared_ptr<TypedNode> node)
        : node_{std::move(node)} {}

public:
    // public ctor to create a leafnode from a tensor
    explicit Variable(Tensor<T, N> value)
        : node_{std::make_shared<Leaf>(std::move(value))} {}

    // const ref stops clients from arbitrarly modifying intermediate calc
    const Tensor<T, N> &data() const {
        return node_->data;
    }

    const Tensor<T, N> &grad() const {
        return node_->grad;
    }

    // Extract the numerical value of a scalar variable (rank 0).
    // Allows clients to write loss.item() instead of loss.data()().
    T item() const requires (N == 0) {
        return node_->data(); // data member and then () is overloaded
    }

    // Create a multiplication node that stores both operands
    // so we can propagate gradients back to them later.
    Variable operator*(const Variable &other) const {
        return Variable{
            std::make_shared<detail::MulNode<T, N>>(
                node_, other.node_)
        };
    }

    // matrix multiplication is only available for matrices
    Variable matmul(const Variable &other) const requires (N == 2) {
        return Variable{
            std::make_shared<detail::MatMulNode<T>>(
                node_, other.node_)
        };
    }

    // add a rank-one bias to each row of a matrix
    Variable add_bias(const Variable<T, 1> &bias) const
        requires (N == 2) {
        return Variable{
            std::make_shared<detail::BiasNode<T>>(
                node_, bias.node_)
        };
    }

    // tanh preserves the shape and rank of the input
    Variable tanh() const {
        return Variable{
            std::make_shared<detail::TanhNode<T, N>>(node_)
        };
    }

    // look up the embedding for each word and combine
    // consecutive words into training examples
    Variable embedding(std::span<const std::size_t> ids,
                       std::size_t context) const requires (N == 2) {
        return Variable{
            std::make_shared<detail::EmbeddingNode<T>>(
                node_, ids, context)
        };
    }

    Variable<T, 0> cross_entropy(std::span<const std::size_t> targets) const
        requires (N == 2) {
        return Variable<T, 0>{
            std::make_shared<detail::CrossEntropyNode<T>>(node_, targets)
        };
    }

    // Create a sum node that remembers its input.
    // Summing all elements always produces a scalar,
    // so we return a rank-zero Variable. b/c if we just wrote Variable it would
    // just assume that it was the same type as our current one
    Variable<T, 0> sum() const {
        return Variable<T, 0>{
            std::make_shared<detail::SumNode<T, N>>(node_)
        };
    }

    // Run backprop starting from a scalar loss.
    void backward() const requires (N == 0) {
        // Collect each reachable node once in topological order
        std::unordered_set<detail::Node *> seen;
        std::vector<detail::Node *> order;

        node_->collect(seen, order);

        // Clear gradients from previous backward passes so they don't add
        for (auto node : order) {
            node->zero_grad();
        }

        // derivative of itself is 1
        node_->grad() = T{1};

        // traverse in reverse so each node gets all gradients before
        // propogating to inputs
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            (*it)->backward_step();
        }
    }

    // call once per parameter after backward()
    void step(T rate) {
        if (!node_->inputs().empty()) {
            throw std::logic_error{
                "only leaf variables can be updated"
            };
        }

        auto values = node_->data.values();
        const auto g = node_->grad.values();

        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] -= rate * g[i]; // perform update
        }
    }

};

} // namespace rahml::tensor
