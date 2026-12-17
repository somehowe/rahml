# rahml: a small neural network library in C++20
[![Build and demo](https://github.com/somehowe/rahml/actions/workflows/ci.yml/badge.svg)](https://github.com/somehowe/rahml/actions/workflows/ci.yml)

[Design and UML](docs/design.pdf) · [Demo guide](docs/demo.md) · [Example client](examples/two_output_regression.cc) · [Original proposal](docs/proposal.md)

rahml is a small C++20 neural network library that I am building from scratch.
It supports scalar automatic differentiation, fully connected layers, Tanh
and ReLU. You can train a model on CSV data using full-batch or mini-batch
SGD, save its weights and load them later to make predictions.
I also implemented automatic differentiation for n-dimensional
tensors and used it to train a small word predictor.

## Word prediction

```bash
make words
./build/words cats
./build/words --sample --seed 42 cats
./build/words --sample --seed 7 cats
```

`make words` trains on [sixteen sentences](examples/phrases.txt) and
checks four held-out prompts against a word-frequency baseline.
With a prompt, the model uses the last three words to rank the next
tokens. For `cats`, the top two are `say` (50.38%) and `eat` (46.52%).

By default the model takes the most likely token at each step.
`--sample` draws from the full distribution, including the stop token
`<end>`. Changing the sampling seed leaves the initial top five unchanged.
Omit `--seed` for a fresh draw. Each run retrains the model.

To train on rahml's source code and start with a comment marker, run

```bash
cat src/*.cc examples/*.cc tests/*.cc | ./build/words --code --sample --seed 42 //
```

## Linear regression demo

```bash
make regression
```

Trains `y = w*x + b` on examples from `y = 2*x + 1`.

The training data is loaded from [linear_regression.csv](examples/linear_regression.csv).
Each row contains one input followed by one target, with no header.

The model starts with both its weight and bias set to zero and trains
for 100 full-batch updates using SGD with a learning rate of 0.1.

The output shows decreasing loss and parameters approaching `w=2`
and `b=1`. The demo then prints the model's prediction for `x=3`.

Build requirements: GCC 15 (I am using 15.2.0) and Make

## Saving and loading weights

Running `make regression` also saves the trained model's weights and
bias to `build/regression.weights`.

```bash
make regression
make predict
```

The second command loads the saved weights into a new model and makes
predictions for each input in [predict.csv](examples/predict.csv).

```text
3 -> 7
4 -> 9
5 -> 11
```

You can also supply your own CSV containing one input per line
with no header.

```bash
./build/predict < my_inputs.csv
```

Running `make clean` removes the saved weights.

## XOR demo

Run `make xor` to train a `2 -> 8 -> 1` tanh network on all four XOR
inputs. It prints each prediction, the final mean squared error and
a labelled prediction grid.

The training configuration can be changed from the command line.

| Option | Default | Description |
|---|---|---|
| `--width` | 8 | Number of hidden neurons |
| `--epochs` | 150 | Passes through the training data |
| `--lr` | 0.2 | Learning rate |
| `--batch-size` | 4 | Examples per parameter update |
| `--seed` | 42 | Random initialization and shuffling |
| `--optimizer` | sgd | Either `sgd` or `momentum` |

For example, to train using mini-batches of two examples and
momentum SGD:

```bash
./build/xor --epochs 200 --lr 0.03 --batch-size 2 --seed 7 --optimizer momentum
```

Momentum SGD keeps a velocity for each parameter between updates.
The default momentum coefficient is 0.9.

## Writing your own layer

In [this example](examples/two_output_regression.cc), I define a `Square`
layer by deriving from `rahml::Module`. Its `forward` method calculates
`x * x` for each input. Since `Value` already supports multiplication,
`backward()` can calculate the gradients automatically. The layer has no
weights or biases of its own, so `parameters()` returns an empty vector.

I put `Square` between two linear layers to train a model that predicts
both the sum and the difference of two numbers.

```cpp
std::mt19937 rng{42};
rahml::Sequential model;
model.emplace<rahml::Linear>(2, 6, rng);
model.emplace<Square>();
model.emplace<rahml::Linear>(6, 2, rng);
```

Run `make client` to train on all nine pairs of inputs from `{-1, 0, 1}`.
The model trains for 500 full-batch updates with a learning rate of 0.2.
The program then checks both predictions on three new pairs. For example,
given `3` and `2`, the outputs should be within 0.01 of `5` and `1`.

## Build and run
```bash
make
./build/demo 2 3
```

The demo calculates (x + y) * y and its derivatives:

```text
result = 15
x.grad = 3
y.grad = 8
```

## Tests
```bash
make test
```
