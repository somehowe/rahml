# rahml demo

I'd build these from the project root before the demo. The
[checks for all 50 items](#where-i-tested-the-50-items-in-my-proposal) are at the bottom.

```bash
make -j2
make -j2 build/test build/tensor_test build/client build/linear_regression \
    build/predict build/xor
```

## What does backward() actually do?

```bash
./build/demo 2 3
```

Same example as DD1. `(x + y) * y` gives 15 and the gradients are 3 and 8.
Why 8? I get 3 from the `y` inside the brackets and 5 from the one outside.
Both refer to the same `Value`.

```bash
./build/demo --graph
./build/demo --dot
```

In [this example](../examples/demo.cc#L14-L39) I reuse a whole calculation.

```cpp
auto a = x * x;
auto result = a + c * a;
```

This is similar to the expression trees from A3Q2. Here I use the same
node for `a` twice. For `x = 3` and constant `c = 2`, I get 27.

Look for `#1 mul data=9 grad=3 <- #0 #0`. The gradient of `a` is
`1 + c = 3`. Both inputs are `x`, so `x.grad()` gets `3 * 3 + 3 * 3 = 18`.
The two edges are labelled `left` and `right` in the DOT output.

## Training a model and using it in another program

```bash
cat examples/linear_regression.csv
make -s regression
cat build/regression.weights
make -s predict
```

I only gave it inputs from -2 to 2. It learns `y = 2x + 1`, prints
`3 -> 7` and exits. The second program loads the weights and prints
`3 -> 7` again, then `4 -> 9` and `5 -> 11`. Don't run `make clean` in between.

```bash
printf '10\n' | ./build/predict
printf '3\nbad\n' | ./build/predict
```

I can give it 10 and get 21. The second command should fail on row 2.

## XOR and a layer defined by the client

```bash
make -s xor
./build/xor --width 12 --epochs 200 --lr 0.03 \
    --batch-size 2 --seed 7 --optimizer momentum
make -s client
```

I only trained XOR on the four corners of the grid. Both runs should get
4/4 with MSE below 0.05. The matching inputs should give negative values.

For `make client` I put [Square](../examples/two_output_regression.cc#L11-L28)
between two linear layers. I just wrote `x * x` since the graph already
knows how to differentiate that. For `(3, 2)` I should get about 5 and 1
(the sum and difference).

## A few tests I'd show

```bash
./build/test && echo "Scalar tests passed"
./build/tensor_test
```

- [Loading weights](../tests/value_test.cc#L744-L771). What if the file has
  99 for the weight and `oops` for the bias? I should still have 2 and 1.
- [3D tensor](../tests/tensor_test.cc#L31-L48). For shape `{3, 5, 6}`,
  `x(2, 3, 4)` is at index `2 * 30 + 3 * 6 + 4 = 82`.
- [Embeddings](../tests/tensor_test.cc#L263-L294). I look up IDs
  `[1, 2, 1, 0]` and sum the results. Row 1 contributes twice, so its
  gradient is 2. Open the assertion to see the update `5 - 0.5 * 2 = 4`.
- [Cross-entropy](../tests/tensor_test.cc#L296-L312). Two scores of 1000
  should still give 50/50. I subtract 1000 before exponentiating to
  avoid overflow. The loss is `ln(2)`, about 0.693147.

## Can it finish a sentence it hasn't seen?

```bash
cat examples/phrases.txt
make -s words
./build/words the cats say
```

I included `my cats say meow` and `the dogs say woof` but left out
`the cats say`. It predicts `meow` (97.60%) then uses `cats say meow`
to predict the next word.

The 4/4 is for [four next words](../examples/words.cc#L286-L326). Each
occurs 4 times in 108 targets. Going by frequency gives a loss of
`-ln(4/108)`, about 3.30, compared to 0.0231 for the model.

```bash
./build/words cats
./build/words --sample --seed 42 cats
./build/words --sample --seed 7 cats
```

What if I only give it `cats`? I get 50.38% for `say` and 46.52% for
`eat` all three times. Each run retrains from the same starting weights.
The seed here only affects sampling. With 42 I got
`cats eat fish for dinner` and with 7 I got `cats say meow at night`.

I print the top five but sample from every token except `<start>`.
Try a file with just `a`. The probabilities for `a` and `<end>` should
add up to 100%.

```bash
printf 'a\n' | ./build/words --code a
```

If there's time, I can train rahml on its own code and have it finish a
comment. This takes longer and the output depends on which files I pass in.

```bash
cat src/*.cc examples/*.cc tests/*.cc | ./build/words --code --sample --seed 42 //
```

## Where I tested the 50 items in my proposal

The numbers match [my original marking scheme](proposal.md#proposed-marking-scheme).

<details>
<summary>Show all 50 items and links to the code</summary>

| # | Test | What I expect |
|---:|---|---|
| 1 | [Tracked value and constant](../tests/value_test.cc#L858-L877) | Both start at gradient 0. Only the tracked one gets a gradient. |
| 2 | [Addition](../tests/value_test.cc#L56-L71) | Sum 5, gradients 1 and 1. |
| 3 | [Subtraction](../tests/value_test.cc#L156-L164) | Difference 3, gradients 1 and -1. |
| 4 | [Multiplication](../tests/value_test.cc#L89-L97) | Product -8, gradients -2 and 4. |
| 5 | [Division](../tests/value_test.cc#L189-L196) | Quotient 4, gradients 0.5 and -2. |
| 6 | [Negation](../tests/value_test.cc#L149-L154) | Value -3, gradient -1. |
| 7 | [Squaring](../examples/two_output_regression.cc#L30-L54) | Inputs -2 and 3 give 4 and 9 with gradients -4 and 6. |
| 8 | [tanh](../tests/value_test.cc#L235-L272) | Slope 1 at 0 and about 0.42 at ±1. |
| 9 | [ReLU](../tests/value_test.cc#L276-L314) | Slopes 0, 0 and 1 at -2, 0 and 3. |
| 10 | [Number on either side](../tests/value_test.cc#L317-L365) | At 4, `x/2 + 2/x` gives 2.5 with slope 0.375. |
| 11 | [DD1 example](../tests/value_test.cc#L121-L128) | Output 15, gradients 3 and 8. |
| 12 | [Same input twice](../tests/value_test.cc#L101-L105) | Squaring 3 gives gradient 6. |
| 13 | [Same square twice](../tests/value_test.cc#L975-L990) | `a + a` gives 18, with gradients 2 for `a` and 12 for `x`. |
| 14 | [Reusing a square](../tests/value_test.cc#L137-L144) | At 2, `x³ + x²` gives 12 with slope 16. |
| 15 | [Detach](../tests/value_test.cc#L878-L896) | Detaching one factor changes the gradient from 6 to 3. |
| 16 | [Changing a weight](../tests/value_test.cc#L369-L381) | Rebuilding the square changes the gradient from 4 to 6. |
| 17 | [Calling backward twice](../tests/value_test.cc#L121-L133) | Still 3 and 8. |
| 18 | [Numerical derivative](../tests/value_test.cc#L397-L406) | Both methods give 5 at `x = 2`. |
| 19 | [Checking all seven parameters](../tests/value_test.cc#L897-L973) | Original values survive a mismatch or an exception. |
| 20 | [Text and DOT](../tests/value_test.cc#L975-L1015) | One node for `x`, two edges to the multiplication. |
| 21 | [Linear](../tests/value_test.cc#L441-L455) | `[2, 3, -1]` gives `[12, 25]`. |
| 22 | [Weight gradients](../tests/value_test.cc#L457-L468) | `[2, 3, -1]` and `[4, 6, -2]`. |
| 23 | [Bias gradients](../tests/value_test.cc#L457-L464) | 1 and 2 at indices 3 and 7. |
| 24 | [ReLU layer](../tests/value_test.cc#L795-L815) | Outputs `[0, 0, 3]`, gradients `[0, 0, 2]`. |
| 25 | [Tanh layer](../tests/value_test.cc#L472-L485) | Gradients 1 and about 0.84. |
| 26 | [Sequential](../tests/value_test.cc#L489-L516) | Same result as calling each layer myself. |
| 27 | [Nested Sequential](../tests/value_test.cc#L492-L516) | The inner block still gives the same overall result. |
| 28 | [Shared weights](../tests/value_test.cc#L526-L549) | Three uses, two parameters, gradients 80 and 32. |
| 29 | [Missing input](../tests/value_test.cc#L431-L436) | `Linear` throws `invalid_argument`. |
| 30 | [Custom layer](../examples/two_output_regression.cc#L90-L95) | `Square` fits between two linear layers. |
| 31 | [Mean squared error](../tests/value_test.cc#L552-L557) | Errors 1 and 3 give MSE 5. |
| 32 | [MSE gradients](../tests/value_test.cc#L552-L560) | 1 and 3. |
| 33 | [SGD](../tests/value_test.cc#L563-L580) | `2 - 0.1 * 4 = 1.6`. |
| 34 | [Unused weight](../tests/value_test.cc#L569-L580) | Its old gradient of 6 gets cleared. The weight stays at 3. |
| 35 | [Momentum](../tests/value_test.cc#L818-L845) | After two steps the weight is 0.92 and the bias is -0.46. |
| 36 | [Mean batch loss](../tests/value_test.cc#L583-L607) | Gradients -14 and -6 move the weight and bias to 1.4 and 0.6. |
| 37 | [Short last batch](../tests/value_test.cc#L610-L637) | Batches of 2, 2 and 1 move the bias to 0.875. |
| 38 | [Shuffle](../tests/value_test.cc#L617-L632) | All five inputs once, in the order given by seed 42. |
| 39 | [XOR options](../examples/xor.cc#L34-L91) | Change the training settings from the command line. |
| 40 | [Epoch loss](../tests/value_test.cc#L633-L637) | `(2 * 1 + 2 * 0.25 + 0.0625) / 5 = 0.5125`. |
| 41 | [Reading CSV](../tests/value_test.cc#L640-L655) | First row gives inputs `[1, 2]` and targets `[3, -1]`. |
| 42 | [Invalid CSV](../tests/value_test.cc#L658-L683) | All ten bad rows report row 2. |
| 43 | [Saving and reloading](../tests/value_test.cc#L718-L743) | Both parameters come back exactly. |
| 44 | [Invalid weights](../tests/value_test.cc#L744-L771) | The weight and bias stay at 2 and 1. |
| 45 | [Regression](../examples/linear_regression.cc#L30-L59) | Starting from zero with rate 0.1, MSE is below 0.001 by step 20. |
| 46 | [New inputs](../examples/predict.cc#L26-L37) | 3, 4 and 5 give 7, 9 and 11. |
| 47 | [XOR](../examples/xor.cc#L165-L191) | All four signs correct, MSE below 0.05. |
| 48 | [Prediction grid](../examples/xor.cc#L196-L209) | Opposite corners have matching signs. |
| 49 | [Hidden layer width](../examples/xor.cc#L126-L132) | Both linear layers use the new width. |
| 50 | [Sum and difference](../examples/two_output_regression.cc#L56-L70) | Each prediction is within 0.01 on [three new pairs](../examples/two_output_regression.cc#L113-L115). |

</details>
