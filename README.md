# rahml: a small neural network library in C++20
[![Build and demo](https://github.com/somehowe/rahml/actions/workflows/ci.yml/badge.svg)](https://github.com/somehowe/rahml/actions/workflows/ci.yml)

[What I am building](docs/proposal.md) & [Example Client](examples/scaled_sine_skip.cc)

rahml is a C++20 neural network lib in development. Currently, it supports scalar autodiff with addition, subtraction, multiplication, division, and unary negation.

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
and `b=1`. Assertions check that training reaches those values.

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
Run `make xor` to train a `2 → 8 → 1` tanh network on all four XOR inputs.
The demo uses seed 42, a learning rate of 0.2, and 150 full-batch updates.
It prints each prediction, the final mean squared error, and a labelled prediction grid.

To try four hidden neurons, run `./build/xor --width 4`.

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
