# rahml

**CS246E Final Design Document | Ryan Howe**

## 1. Introduction
I built rahml so that someone could put together and train a
neural network in C++20 without having to calculate derivatives
by hand.

Even the small neural network I used to learn XOR has 33 trainable
parameters. Every time we train it, we need to know how changing
each of these numbers would affect our error.

The main idea behind rahml is to keep track of the calculations
that produced a particular number. Starting at the error, we can
then follow these calculations backwards to determine all 33
derivatives in a single pass. This is called reverse-mode
automatic differentiation.

## 2. Overview

### Training a neural network
The following is a simplified version of `examples/xor.cc`
showing how someone could construct a neural network and perform
one training update.

```cpp
std::mt19937 rng{42};

// the model makes the predictions
rahml::Sequential model;
model.emplace<rahml::Linear>(2, 8, rng);
model.emplace<rahml::Tanh>();
model.emplace<rahml::Linear>(8, 1, rng);

// loss measures the prediction errors
rahml::MeanSquaredError loss;
// optimizer updates the parameters
rahml::SGD optimizer{model.parameters(), 0.2};
rahml::Trainer trainer{model, loss, optimizer};

std::vector<rahml::Example> batch{
    {{0, 0}, {-1}}, {{0, 1}, {1}},
    {{1, 0}, {1}},  {{1, 1}, {-1}}
};

// goes through all examples, avg loss, runs backprop, updates parameters, and
// returns average loss from the before the update
double mse = trainer.train_batch(batch);
```

Consider the second example. Our inputs are 0 and 1, so we want
our network to predict 1.

The first Linear layer calculates eight weighted sums, each
with its own bias. Tanh applies a nonlinear function to each
of these numbers and the final Linear layer combines them into
a single prediction.

The trainer does this for all four examples and calculates the
average squared error. This average is still a `Value` object,
meaning it remembers the calculations that produced it.

The trainer clears the old gradients, calls `backward()` on the
average and asks the optimizer to update the parameters. The
returned `mse` is the error before this update.

Repeating this process allows the network to learn.

### Structure of the library

## 3. Updated UML

## 4. Design

### 4.1 Computation graph ownership
One of the first problems I encountered was deciding who should
own the intermediate calculations in a computation graph.

Consider the following function.

```cpp
rahml::Value twice_square(rahml::Value x) {
    auto a = x * x;
    return a + a;
}
```

Suppose a client then does the following.

```cpp
rahml::Value x{3.0};
auto z = twice_square(x);
z.backward();
```

By the time we call `backward()`, the local variable `a` has
already gone out of scope. However, we still need the
multiplication that produced it to calculate the derivative
of `z` with respect to `x`.

I decided to separate the object that the client interacts
with from the underlying computation graph. A `Value` is
essentially a small handle containing a `std::shared_ptr<Node>`.

Passing `x` by value copies this handle. Consequently, the
original `x` and the copy inside the function refer to the
same node and accumulate gradients in the same place.

Each operation node also stores shared pointers to the nodes
that produced its inputs. When `a` goes out of scope, the
addition node still holds two references to the multiplication
node, keeping it alive.

I considered using `unique_ptr` to manage the nodes. However,
a computation graph is not necessarily a tree. Two operations
can depend on the same intermediate result, so giving each
operation exclusive ownership of its inputs would be problematic.

Another option would have been to create a separate graph
object responsible for owning all the nodes. This could reduce
the overhead of reference counting, but would introduce another
lifetime to manage. For example, what should happen if a client
keeps a Value after the graph object is destroyed?

I decided that the overhead of `shared_ptr` was a reasonable
tradeoff for allowing clients to freely copy and return Values.

An important detail is that each operation only owns references
to previously created nodes. Since there are no owning references
back to the result, these relationships cannot form cycles.

Consequently, intermediate nodes are automatically released
when their last owners disappear. The model's weights and
biases remain alive between batches because they are still
held by the layers and optimizer.

### 4.2 Automatic differentiation
The previous example contains three unique nodes but four
input edges. This distinction becomes particularly important
when calculating gradients (because of gradient accumulation).

Each arithmetic operator creates an appropriate derived Node
object. For example, multiplying two Values creates a `MultNode`.
Each derived class implements a virtual `backward_step()` method
which describes how to pass its gradient to its inputs.

In `src/autograd.cc`, `collect_nodes()` performs a depth-first
traversal of the computation graph. An `unordered_set` of node
addresses prevents us from visiting the same node multiple
times. Each node is appended to a vector after all of its
inputs have been visited.

This gives us a topological ordering of the graph. Processing
this ordering backwards ensures that each node receives all
of its gradient contributions before passing them to its
own inputs.

In our example, we start by setting the gradient of `z` to 1.

Since both inputs of the addition refer to `a`, each contributes
1 to its gradient, giving us a total of 2.

The multiplication then contributes $2 \times 3 = 6$ to each
of its inputs. Both inputs refer to `x`, so its final gradient
is 12.

This is why we visit each node once while still processing
every input edge. Removing duplicate inputs would give us an
incorrect derivative.

The client can also choose which paths contribute gradients.
For example, `x.detach() * x` still evaluates to 9 when `x`
is 3, but its derivative with respect to `x` is 3 because the
detached copy is an independent constant.

### 4.3 Modules and model composition

I wanted to be able to take an entire neural network and use
it as a layer inside another neural network. I used the
**Composite design pattern** to accomplish this.

`Sequential` inherits from `Module` and also contains a vector
of `std::unique_ptr<Module>`. Its `forward()` method passes
the outputs of each module to the next one, regardless of
whether that module is a Linear layer, an activation function
or another Sequential.

Unlike the computation graph, each layer belongs to a single
sequence, making `unique_ptr` appropriate here. I also disabled
copying in Module because copying a layer's Value objects would
silently share its trainable parameters with the original layer.

I implemented `emplace()` using variadic templates and perfect
forwarding so that clients can supply the arguments required
by whichever layer they are constructing.

One interesting problem was deciding what to do if two layers
share a weight. Both uses should contribute to its gradient,
but the optimizer should only update it once.
`Sequential::parameters()` removes duplicates by comparing
underlying node addresses, since two independent weights could
happen to contain the same numerical value.

### 4.4 Training and optimization

I used the **Strategy design pattern** to separate the training
process from the choice of loss function and optimization
algorithm. The Trainer stores references to these objects,
leaving the client responsible for their lifetimes.

For example, SGD updates each parameter using its current
gradient. MomentumSGD additionally maintains a velocity for
each parameter so that previous gradients influence future
updates. The trainer simply calls `step()` in either case.

Why clear gradients in both the optimizer and `backward()`?
Suppose a parameter contributed to the previous batch's loss
but was unused in the current batch. The current computation
graph would never reach that parameter, so it could still
contain its previous gradient. Calling `optimizer.zero_grad()`
solves this problem.

For mini-batch training, `train_epoch()` shuffles the examples
and uses `std::span` to create views of the dataset without
copying each batch. When reporting the epoch loss, I weight
each batch's mean loss by its actual size to account for a
potentially smaller final batch.

### 4.5 Exception safety and model persistence

The linear regression example trains a model using data loaded
from a CSV file. After learning $y = 2x + 1$, the program saves
its parameters. A separate program constructs a model with the
same architecture, loads these parameters and makes predictions
on new inputs.

I wanted `load_weights()` to provide the **strong exception
guarantee** with respect to the model.

Suppose our model has a weight of 2 and a bias of 1. If a file
contains a new weight of 99 followed by an invalid bias,
updating each parameter as we read it would leave the model
partially modified.

Even making a backup by copying the original vector of Values
would fail because the copies share the same underlying nodes.

Instead, I read the parameters into a temporary vector of
doubles and validate the entire file before modifying the model.

I also used **RAII** in my numerical gradient checker. Checking
each derivative requires temporarily changing a parameter.
A local `Restore` object restores its original value in its
destructor, even if the client's evaluation function throws
an exception.

### 4.6 Computation graph visualization

I wanted clients to be able to visualize their computation
graphs without giving them access to the underlying Node
objects.

`Value::trace()` reuses the topological traversal described in
section 4.2 and creates a vector of `TraceNode` objects
containing the information needed for display. Each node's
position in the vector becomes its ID.

I used the **Strategy pattern** again by introducing an abstract
`GraphRenderer` class with two concrete implementations,
`TextRenderer` and `DotRenderer`.

Creating this representation requires additional memory when
tracing a graph, but allows someone to implement another output
format without allowing them to modify the automatic differentiation engine.
For example, they could make mermaid syntax if they wanted.

### 4.7 Changes from the original design

## 5. Extra Credit Features

## 6. What would I have done differently?

## 7. Conclusion