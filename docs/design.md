# rahml

**CS246E Final Design Document | Ryan Howe**

## 1. Introduction

I built rahml so that someone could train a neural network in C++20
without having to calculate derivatives by hand. Even my small XOR model
has 33 weights and biases. To decide how to update them, I need to know
how each one affects the error. By recording the calculations that
produced the error and following them backwards, rahml finds all 33
derivatives in one pass. This is called **reverse-mode automatic
differentiation**.

## 2. Overview

For XOR, I want the network to predict 1 when the inputs differ and
−1 when they match. Here is one training update using the model from
`examples/xor.cc`.

```cpp
std::mt19937 rng{42};
rahml::Sequential model;
model.emplace<rahml::Linear>(2, 8, rng);
model.emplace<rahml::Tanh>();
model.emplace<rahml::Linear>(8, 1, rng);

rahml::MeanSquaredError loss;
rahml::SGD optimizer{model.parameters(), 0.2};
rahml::Trainer trainer{model, loss, optimizer};

std::vector<rahml::Example> batch{
    {{0, 0}, {-1}}, {{0, 1}, {1}},
    {{1, 0}, {1}},  {{1, 1}, {-1}}
};
double mse = trainer.train_batch(batch);
```

Take the second example, `(0, 1)`. Each of the eight hidden neurons
computes a weighted sum plus a bias. Here the first input is zero,
so each neuron gives us its second weight plus its bias. `Tanh`
applies a nonlinear function to these eight results and the last
layer combines them into one prediction. Without `Tanh`, the two
`Linear` layers would collapse into one, which cannot learn XOR.

`Trainer` averages the four squared errors. This average is still a
`Value`, so it remembers how each prediction contributed to the error.
The trainer clears old gradients and calls `backward()` on the average.
Here, stochastic gradient descent (SGD) subtracts 0.2 times each
parameter's gradient from that parameter. The returned `mse` is the
error **before** the update.

## 3. Structure of the library

The client owns the model, loss and optimizer. `Trainer` borrows all
three and builds a fresh computation graph for each batch.
`Module::forward()` returns a vector of `Value` objects.
`Loss::evaluate()` compares them with the targets and returns a
single `Value` for that example.

For example, I wrote a `Square` layer in `examples/two_output_regression.cc`.
Its `forward()` multiplies each input by itself. The multiplication rule
already gives me the derivative, and `parameters()` returns an empty
vector because there is nothing to learn in this layer. I put `Square`
between two linear layers and used the same trainer to predict both the
sum and the difference of two numbers.

## 4. Design

### 4.1 Computation graph ownership

Who owns the multiplication once this function returns?

```cpp
rahml::Value twice_square(rahml::Value x) {
    auto a = x * x;
    return a + a;
}
```

Suppose I pass in `x` with a value of 3 and call `backward()` on the
result. The local variable `a` is already gone. I still need the
multiplication, and I want the gradient to end up in the caller's `x`.

A `Value` holds a `std::shared_ptr<Node>`. Passing `x` by value copies
the handle, so both copies refer to the same gradient. The addition
node holds two pointers to the multiplication node, keeping it alive.
Each operation owns only earlier nodes, so these links cannot form a
cycle.

A single graph owner could save the cost of reference counting, but
then a client keeping an intermediate result would also have to keep
the graph alive. With shared ownership, unused intermediates disappear
after each batch. The layers and optimizer keep the parameters alive.

### 4.2 Automatic differentiation

There are **three nodes and four input edges** in `twice_square`.
In `src/autograd.cc`, `collect_nodes()` visits each node once by address
and appends it after its inputs. Reversing this order lets each node
receive all its contributions before its virtual `backward_step()`
passes them to its inputs.

The result starts with gradient 1. Each input of the addition
contributes 1 to `a`, giving 2. The multiplication then contributes
$2 \times 3 = 6$ to each input. Both inputs are `x`, so its gradient is
**12**. Each input edge matters, even when two edges share a node.

The client can stop a gradient explicitly. At `x = 3`, both `x * x`
and `x.detach() * x` evaluate to 9. Their gradients are 6 and 3
respectively, since `detach()` makes the first operand a constant.

### 4.3 Modules and model composition

I used the **Composite pattern** so I could put an entire network
inside another one. `Sequential` is a `Module` and owns its children
through `std::unique_ptr<Module>`. Its variadic `emplace()` uses perfect
forwarding to construct each layer before inserting it. If construction
throws, the sequence stays intact.

I disabled copying in `Module` because copying a layer's `Value` objects
would silently share its weights. When two layers deliberately share a
weight, both uses contribute to its gradient, but the optimizer should
update it once. `Sequential::parameters()` removes duplicates by node
address because two independent weights can both happen to be 3.

### 4.4 Training and optimization

I used the **Strategy pattern** for the loss and optimizer. With
`MomentumSGD`, each parameter has a velocity that carries information
from earlier gradients into the next update. The trainer still just
calls `step()`.

Why clear gradients twice? `backward()` clears only reachable nodes.
If a weight was used in the previous batch and skipped in this one,
it could still have its old gradient. `optimizer.zero_grad()` clears
every parameter the optimizer could update.

`train_epoch()` shuffles the examples and uses `std::span` to take
batches without copying them. I weight each batch's mean loss by
its size so a final batch of one example counts a quarter as much
as a batch of four.

### 4.5 Exception safety and model persistence

`load_csv()` checks the number of columns and reports the row of a
malformed field. The regression client trains on $y = 2x + 1$ and saves
the weights. A second process rebuilds the same model, loads those
weights and predicts 9 for a new input of 4.

Suppose a file contains a new weight of 99 followed by an invalid bias.
Updating as I read would leave the model half changed. A backup made by
copying `Value` objects would change along with it. In `src/weights.cc`,
I read the numbers into a temporary vector of doubles, check the entire
file and verify that every parameter is a leaf before changing any of them.
This gives `load_weights()` the **strong exception guarantee** for the model.

I used **RAII** for a related problem in `check_gradients()`. To check
a derivative numerically, I evaluate the loss just above and below
the parameter's current value. A local `Restore` object puts the
original number back in its destructor even if the evaluation throws.

### 4.6 N-dimensional tensors

In `src/tensor.cc`, `Tensor<T, NumDim>` fixes the element type and
number of dimensions at compile time. I store the shape in a
`std::array` and the elements in one contiguous `std::vector<T>`.
A constraint on `operator()` checks the number of indices at compile
time. The sizes are supplied at runtime, so I check each index
against its dimension as I calculate the offset.

For a tensor of shape `{2, 3, 4}`, each slice has 12 elements. Writing
42 to `x(1, 0, 2)` skips one slice and two more elements, so
`x.values()[14]` is 42. The same indexing loop works for any rank.

Elementwise multiplication preserves the shape, while `sum()` returns
a rank-zero tensor. For `v = [1, 2, 3]`, `(v * v).sum()` gives 14.

### 4.7 Changes from the original design

My first UML included templates for custom unary and binary operations.
Composing existing operations was enough for `Square`, so I left those
templates out. I also split the proposed `Trainer::fit()` into
`train_batch()` and `train_epoch()` so the client controls when to
report progress.

My original UML gave `Tensor` responsibility for both storage and
automatic differentiation. That raised a question about copying.
If I copy a matrix and change an entry, I want the original left
alone. If I pass a weight to an optimizer, I want the model to see
the update. I kept `Tensor` copies independent. In my revised design,
copies of a `Variable` would share a computation node and its gradient.

I spent longer than planned on the scalar library and its clients.
My original word prediction design included learned embeddings.
In a smaller experiment, a network built with the scalar library
memorized four training phrases.

## 5. Extra Credit Features

**Graphviz output.** I extended the text trace with a second rendering
strategy. `Value::trace()` gives each node its position in the topological
order as an ID. Both renderers read a span of `TraceNode` snapshots,
keeping the graph private. Run `./build/demo --dot` to see how
`DotRenderer` represents `x * x` with one node for `x` and two edges
labelled left and right.

**Memory management.** Vectors and smart pointers own the storage.
I use raw node pointers only to compare identities. LeakSanitizer
reported no leaks in the scalar tests or demos.

## 6. Final Question

**What would I have done differently if I could start over?**

On A2, I didn't write any tests for my deque. I had a ton of bugs and it was easier to just start over.
That cost me about
15 extra hours. With rahml, I think I went a little too far in the
other direction.

For example, I tested whether `check_gradients()` evaluates the loss
exactly 15 times for a network with seven parameters. A different
way of approximating derivatives could break that test even if every
gradient was correct. I'd keep the test that forces an exception
halfway through and checks that every weight and bias gets restored.
Otherwise, someone could change their model just by checking it.

Once XOR worked, my next test would have been a small word predictor.
That would have shown me much earlier how quickly the graph grows
when every scalar operation creates a node.

I'd also try using runtime polymorphism to give trainable parameters
a common interface. A weight matrix and a bias vector have different
types because of their ranks, but an optimizer could update both in
the same loop.
