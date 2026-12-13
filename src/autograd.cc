module rahml; // implementation file

import <algorithm>;    
import <cmath>;        
import <memory>;       
import <stdexcept>;    
import <unordered_set>;
import <utility>;    
import <vector>;     
import <unordered_map>;
import <ostream>;
import <cstddef>;
import <string>;
import <span>;

struct Node { // abstract base class
    double data;
    double grad = 0.0;
    bool tracks_grad = false;
    std::vector<std::shared_ptr<Node>> inputs; // the nodes that came
    // together to form it. Ex. y = x + z, y points at x and z

    // we need to own input list, so copy input
    explicit Node(double data, 
        std::vector<std::shared_ptr<Node>> inputs = {}) : 
        data{data}, inputs{std::move(inputs)} {
        // if any of inputs needs grads then we should keep track of ours
        // so we can do the chain rule and pass it down
        // we have moved from the inputs to this->inputs
        for (const auto &input : this->inputs) {
            if (input->tracks_grad) tracks_grad = true;
        }
    }

    // it decides for itself if it should add the grad instead of us having to 
    // check for each type of node if it does
    void add_grad(double amount) {
        if (tracks_grad) grad += amount;
    }

    virtual ~Node() = default;
    virtual const char *op() const = 0; // they need to say what op they are
    virtual void backward_step() = 0; // update inputs' gradients
    virtual void set_data(double) {
        throw std::logic_error{"set_data requires a leaf Value"};
    }
};

struct LeafNode final : Node {
    explicit LeafNode(double data, bool track = true) : Node{data} {
        tracks_grad = track;
    }

    void backward_step() override {} // do nothing b/c no inputs 
                                     // to send gradients too
    // we would not want to throw error when setting this data
    void set_data(double new_data) override {
        data = new_data;
    }
    const char *op() const override {
        return tracks_grad ? "leaf" : "constant";
    }
};

struct AddNode final : Node {
    AddNode(std::shared_ptr<Node> lnode, 
        std::shared_ptr<Node> rnode) : 
        Node{lnode->data + rnode->data, {lnode, rnode}} {}
    const char *op() const override { return "add"; }
    void backward_step() override {
        // Ex. z = x + y (in this example our node is currently z)
        // ∂z/∂x = 1 (because y here would just be some constant)
        // now if a = 10 * z then ∂a/∂x = ∂a/∂z * ∂z/∂x
        // so we pass down what our current grad is too our kids
        inputs[0]->add_grad(grad); // checks if it should be added
        inputs[1]->add_grad(grad);
    }
};

struct NegNode final : Node {
    NegNode(std::shared_ptr<Node> node) : Node{-node->data, {node}} {}
    const char *op() const override { return "neg"; }
    void backward_step() override {
        // Ex. z = -x (in this example our node is currently z)
        // ∂z/∂x = -1, now if a = 10 * z then ∂a/∂x = ∂a/∂z * ∂z/∂x
        // thus we pass down what our grad is to our kids
        inputs[0]->add_grad(-grad); // += -1 * grad
    }
};

struct MultNode final : Node {
    MultNode(std::shared_ptr<Node> lnode,
        std::shared_ptr<Node> rnode) :
        Node{lnode->data * rnode->data, {lnode, rnode}} {}
    const char *op() const override { return "mul"; }
    void backward_step() override {
        // Ex. z = x * y (current node is z)
        // assume y stays constant dz/dx = y (product rule)
        // if a = 10 * z then to find how x affects a we need to use chain rule
        // and distribute to kids: ∂a/∂x = ∂a/∂z * ∂z/∂x = grad * y->data
        inputs[0]->add_grad(grad * inputs[1]->data);
        inputs[1]->add_grad(grad * inputs[0]->data);
    }
};

struct DivNode final : Node {
    DivNode(std::shared_ptr<Node> lnode, 
        std::shared_ptr<Node> rnode) :
        Node{lnode->data / rnode->data, {lnode, rnode}} {}
    const char *op() const override { return "div"; }
    void backward_step() override {
        double x_data = inputs[0]->data;
        double y_data = inputs[1]->data;
        // z = x / y (current node is z). ∂z/∂x = 1/y
        // ex. a = 10 * z so we are finding da/dx so using chain rule multiply
        // by grad
        inputs[0]->add_grad(grad * (1.0 / y_data));
        // ∂z/∂y = x * -1/y^2
        inputs[1]->add_grad(grad * (-x_data / (y_data * y_data)));
    }
};

struct TanhNode final : Node {
    explicit TanhNode(std::shared_ptr<Node> node) : 
        Node{std::tanh(node->data), {node}} {}
    const char *op() const override { return "tanh"; }
    void backward_step() override {
        // the derivative of tanh is 1 - tanh^2(x)
        // so using the chain rule:
        inputs[0]->add_grad(grad * (1.0 - data * data));
    }
};

struct ReLUNode final : Node {
    explicit ReLUNode(std::shared_ptr<Node> node) :
        Node(std::max(0.0, node->data), {node}) {}
    const char *op() const override { return "relu"; }
    void backward_step() override {
        // when <= 0 this function is just y = 0 which has 0 slope
        // so we don't add gradient to this. when > 0 y = x so slope of 1
        if (data > 0.0) {
            inputs[0]->add_grad(grad);
        }
    }
};

// append each node after its inputs. By construction, when we reverse this, it
//   lets each node receive its full gradient before passing it on to inputs.
void collect_nodes(
    const std::shared_ptr<Node> &current,
    std::unordered_set<Node *> &seen,
    std::vector<std::shared_ptr<Node>> &ordered
) {
    if (seen.contains(current.get())) {
        // already visited it in another path
        return;
    }
    seen.insert(current.get()); // so we don't add it multiple times
    for (const auto& input : current->inputs) {
        // do the dependencies first
        collect_nodes(input, seen, ordered);
    }
    ordered.push_back(current);
}

namespace rahml {

Value::Value(std::shared_ptr<Node> node) : node{std::move(node)} {}

Value::Value(double data) : node{std::make_shared<LeafNode>(data)} {}

Value Value::constant(double data) {
    return Value{std::make_shared<LeafNode>(data, false)};
}

bool Value::requires_grad() const {
    return node->tracks_grad;
}

// indpt leaf containing just current val, remembering no history
Value Value::detach() const {
    return Value::constant(data());
}

double Value::data() const {
    return node->data;
}

double Value::grad() const {
    return node->grad;
}

bool Value::is_leaf() const {
    // a leaf doesn't have any other nodes that created it
    // we want the shared pointer to the node to exist and for it to not be
    // pointing back to any because then it would be intermediary, like if
    // it had inputs then those are the ones that created it and not a leaf then
    return node && node->inputs.empty();
}

void Value::set_data(double new_data) {
    node->set_data(new_data);
}

void Value::zero_grad() {
    node->grad = 0.0;
}

// backpropogation:
void Value::backward() {
    // no gradients to propagate if this value doesn't track gradients
    if (!requires_grad()) return;

    std::unordered_set<Node *> seen;
    std::vector<std::shared_ptr<Node>> ordered;
    // find reachable nodes and make order
    collect_nodes(node, seen, ordered); // dependency order for the
                                        // operations that make them up
    // reset to 0, we want to start fresh
    for (const auto &curr : ordered) curr->grad = 0.0;

    std::reverse(ordered.begin(), ordered.end());
    node->grad = 1.0; // seed b/c derivative of itself is always 1
    // propogate
    for (const auto &curr : ordered) {
        // correctly give grads to children
        if (curr->tracks_grad) curr->backward_step();
    }
}

// Collect all nodes that contributed to this Value in topological order,
// create a snapshot of each node, and pass them to the chosen renderer.
void Value::trace(std::ostream &out,
                  const GraphRenderer &renderer) const {
    std::unordered_set<Node *> seen;
    std::vector<std::shared_ptr<Node>> ordered;

    // gives us every reachable node in topologcial order 
    // the base values go first, all the ones needed to compute them go before
    // ex a = x * x then 0 = x and then 1 = a
    collect_nodes(node, seen, ordered);
    // assign each node an id
    std::unordered_map<Node *, std::size_t> ids; // node to id
    // this is what we will give the derived classes so they have info about it
    // and don't have to know about the internals
    std::vector<TraceNode> nodes;

    nodes.reserve(ordered.size());
    for (const auto &curr : ordered) {
        // get the pointer to the node and the idx we are about to place it
        ids.emplace(curr.get(), nodes.size());

        TraceNode info{
            curr->op(),
            curr->data,
            curr->grad,
            curr->tracks_grad,
            {}
        };
        // inputs come first, so we already know their ids
        for (const auto &input : curr->inputs) {
            info.inputs.push_back(ids.at(input.get()));
        }

        nodes.push_back(std::move(info));
    }

    renderer.render(out, nodes);
}

Value Value::operator+(const Value &other) const {
    return Value{std::make_shared<AddNode>(node, other.node)};
}

Value Value::operator+(double number) const {
    // we don't need the grad for a constant
    return *this + Value::constant(number);
}

Value Value::operator-() const {
    return Value{std::make_shared<NegNode>(node)};
}

Value Value::operator-(const Value &other) const {
    // subtracting is the same as adding a negative number
    return *this + (-other); // redirection to using our + and -
}

Value Value::operator-(double number) const {
    return *this - Value::constant(number);
}

Value Value::operator*(const Value &other) const {
    // this will get copy elided away
    return Value{std::make_shared<MultNode>(node, other.node)};
}

Value Value::operator*(double number) const {
    return *this * Value::constant(number);
}

Value Value::operator/(const Value &other) const {
    return Value{std::make_shared<DivNode>(node, other.node)};
}

Value Value::operator/(double number) const {
    return *this / Value::constant(number);
}

Value Value::tanh() const {
    return Value{std::make_shared<TanhNode>(node)};
}

Value Value::relu() const {
    return Value{std::make_shared<ReLUNode>(node)};
}

Value operator+(double number, const Value &value) {
    return value + number; // swap order so it calls function in Value class
}

Value operator-(double number, const Value &value) {
    // here the order does matter, we can't just redirect
    return Value::constant(number) - value;
}

Value operator*(double number, const Value &value) {
    return value * number;
}

Value operator/(double number, const Value &value) {
    return Value::constant(number) / value;
}

}
