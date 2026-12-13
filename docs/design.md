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

### 4.2 Automatic differentiation

### 4.3 Modules and model composition

### 4.4 Training and optimization

### 4.5 Exception safety and model persistence

### 4.6 Computation graph visualization

### 4.7 Changes from the original design

## 5. Extra Credit Features

## 6. What would I have done differently?

## 7. Conclusion