# rahml

**CS246E Final Design Document | Ryan Howe**

## 1. Introduction

I built rahml, which allows someone to train a neural network in C++20
without having to calculate derivatives by hand. Even my small XOR model
has 33 weights and biases. To decide how to update them, I need to know
how each one affects the error. By recording the calculations that
produced the error and following them backwards, rahml finds all 33
derivatives in one pass. This is called **reverse-mode automatic
differentiation**.

## 2. Overview

For XOR, I want the network to predict 1 when the inputs differ and
$-1$ when they match. Here is one training update using the model from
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

### Structure of the library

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

The word predictor uses the same idea, with one graph node for an
entire tensor operation.

## 3. Updated UML

The three diagrams at the end of this doc show the scalar graph and
its renderers, the layers and trainer, and the tensor graph. The two
graphs have separate `Node` base classes.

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

`train_epoch()` shuffles examples and takes batches with `std::span`.
In one test the batches have sizes 2, 2 and 1 and mean losses 1, 0.25
and 0.0625. Weighting each mean by its batch size gives 0.5125 for the
epoch. Each example counts equally.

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

In `src/tensor.cc`, `Tensor<T, NumDim>` stores its shape in a
`std::array` and its elements in one contiguous `std::vector<T>`.
`operator()` checks the number of indices at compile time and their
bounds at runtime.

In `make test`, a tensor of shape `{3, 5, 6}` has 30 elements per
slice and six per row. Writing 42 to `x(2, 3, 4)` skips two slices,
three rows and four elements, so `x.values()[82]` is 42.

In `Variable<T, 2>`, `sum()` calls the private constructor of
`Variable<T, 0>`. I had to make `Variable` friends with itself
because C++ treats these as different classes.

```cpp
template <std::floating_point, std::size_t>
friend class Variable;
```

Now `sum()` can wrap a `SumNode` without exposing the node constructor
to clients. A common `Node` interface lets me traverse both ranks during
backpropagation. Each `TensorNode<T, N>` keeps its own typed data and gradient.

For example, if `v = [1, 2, 3]`, then `(v * v).sum()` is 14. Both
inputs to the multiplication refer to the same node. Adding both
contributions gives the gradient `[2, 4, 6]`.

### 4.7 Word prediction and sentence generation

In `examples/words.cc`, I read one sentence per line from
`examples/phrases.txt`. I assign each word an ID and use it to look up
four trainable numbers in an embedding table. Three consecutive words
give the hidden layer twelve inputs. Its sixteen neurons use `tanh`,
and a second matrix multiplication produces one score per token.

An embedding can occur twice in one batch. In `tests/tensor_test.cc`,
summing the entries for IDs `[1, 2, 1, 0]` gives row 1 a gradient of
2. Both occurrences contribute. With a learning rate of 0.5, its
entry moves from 5 to 4.

I combine softmax and cross-entropy in one operation. Subtracting
the largest score in each row before exponentiating avoids overflow.
Two scores of 1000 should still give each answer probability 1/2
and a loss of $\ln 2$. This is one of the checks in `make test`.

I pad the start of each line so I can start with just one word.
After `the cats say` predicts `meow`, the next input is `cats say meow`.
I stop at the end-of-line token or after twelve predictions.

I exclude padding and use `std::discrete_distribution` to normalize
the weights over all remaining tokens. I show the five most likely
next tokens. By default I pick the first. With `--sample`, I draw
from the full distribution using a separate random number generator.

### 4.8 Changes from the original design

My first UML included templates for custom unary and binary operations.
Composing existing operations was enough for `Square`, so I left those
templates out. I also split the proposed `Trainer::fit()` into
`train_batch()` and `train_epoch()` so the client controls when to
report progress.

My original UML gave `Tensor` responsibility for both storage and
automatic differentiation. That raised a question about copying.
If I copy a matrix and change an entry, I want the original left
alone. If I pass a weight to an optimizer, I want the model to see
the update. I kept `Tensor` copies independent. Copies of a
`Variable` share a computation node and its gradient.

I originally drew a second hierarchy of layers and a trainer for
tensors. In the word client, a lambda composes the operations directly.
This kept the example short, but the client has to call `step()`
once for each parameter after backpropagation.

## 5. Extra Credit Features

### Enhancements to the original project

**Graph rendering.** I extended the text trace (item 20) with
Graphviz DOT output. For `x * x`, both `./build/demo --graph` and
`./build/demo --dot` show one node for `x` and two input edges.
Drawing just one edge would hide a gradient contribution.

I used the **Strategy pattern** so `TextRenderer` and `DotRenderer`
can share a traversal. `Value::trace()` assigns IDs in topological
order and passes a read-only span of `TraceNode` snapshots to a
`GraphRenderer`. The underlying nodes stay private.

**Memory management.** I did not use `new` or `delete`.

### Additional scope for the midterm transfer

I implemented `Tensor<T, NumDim>`, automatic differentiation on tensors
and a word predictor that uses both. `make test` checks the tensor
operations and their gradients, including the repeated word and
equal-score examples in section 4.7.

I could reuse the idea of walking the graph backwards, but I had to
learn some matrix calculus to derive new rules for whole tensors.
For example, if $Y = XW$ and $G$ is the gradient of the loss with
respect to $Y$, then $X^T G$ gives the gradient for $W$ by adding up
each example's contribution to every weight.

`make words` trains on sixteen sentences and checks four three-word
prompts absent from the training file. The model sees `my cats say`
and `the dogs say`, but I held out `the cats say`.
Running `./build/words the cats say` produces `the cats say meow at night.`

Each of the four expected answers occurs four times among 108 training
targets, including periods. A frequency-only predictor assigns each
one probability $4/108$, giving an average loss of 3.2958.
With seed 42 and 500 full-batch updates, the network got all four right
with an average loss of 0.0231 and a perplexity of 1.0234. This tests
recombination of familiar words on a very small sample.

For `./build/words cats`, the top two predictions were `say` (50.38%)
and `eat` (46.52%). With `--sample --seed 42` I got “cats eat fish for
dinner” and with seed 7 I got “cats say meow at night”. The probabilities
stayed the same. I can also train on rahml itself and start with `//`.

```bash
cat src/*.cc examples/*.cc tests/*.cc | ./build/words --code //
```

Generated text sometimes repeats or ends early. I used C++ loops for matrix
multiplication and left out OpenBLAS and the WikiText-2 evaluation.
The word client rejects unknown words and retrains on each run.
Only the scalar client saves weights.

## 6. Final Question

**What would I have done differently if I could start over?**

On A2, I didn't write any tests for my deque and ended up starting
over. With rahml, I think I went a little too far in the other
direction. I think the math can be easy to get wrong, and working
out the expected gradients for my tests made me think more carefully
about each step. For example, `x + x` can give the right sum even if I only
count one of the two contributions to the gradient and get 1 instead of 2
(essentially, there is so much that can go wrong).
I don't regret writing most of those tests, but I do regret how much
time I spent on simple cases like `3 + 2`.

I'd also try using runtime polymorphism to give trainable parameters
a common interface. A weight matrix and a bias vector have different
types because of their ranks, but an optimizer could update both in
the same loop.

Next I'd like to build a small Transformer in rahml. If I added
“cats like to eat fish” and “dogs like to eat bones” to the training
data, my current model would see `like to eat` in both cases. I'd
test whether a Transformer with a longer context could use `cats`
or `dogs` to choose between `fish` and `bones`.
