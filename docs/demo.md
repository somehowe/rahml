# rahml demonstration

Run from the project root. The first ten minutes cover the original 50 items.
The tables below give the exact checks to open if someone asks about a particular item.

## Before the demo

```bash
make -j2
make -j2 build/test build/tensor_test build/linear_regression build/predict
make -j2 build/client build/xor build/words
```

Keep assertions enabled. The scalar test is silent on success. Run regression before prediction to create the checkpoint. Avoid cleaning between those runs.

## First ten minutes

| Time | Run or open | What to show |
|---|---|---|
| 0–1 | `./build/demo 2 3` | For `(x+y)*y`, the result is 15 and the gradients are 3 and 8. |
| 1–2 | `./build/demo --graph` | The constant stays at gradient zero. Point to the two copies of `#0` on the multiplication line. This example computes a different expression, with result 27 and gradient 18. |
| 2–4 | `./build/test && echo "Scalar checks passed"` | Show the checks for shared parameters, the short final batch and failed weight loads. The tables give their locations. |
| 4–5 | `make -s client` | Show the client's `Square` layer and the unseen pair (3, 2). Expect sum 5 and difference 1, within 0.01. |
| 5–7 | `make -s regression` then `make -s predict` | Show the training CSV, the learned weight 2 and bias 1. Both processes print `3 -> 7`. The second also predicts 9 and 11. |
| 7–8 | `make -s xor` | Check the four signs, the final MSE below 0.05 and the labelled grid. |
| 8–9 | Run the width-12 command below | Change all six options in one command. Verify 4/4 again. |
| 9–10 | Try the invalid CSV below | The error names row 2. Use the remaining time for a requested example. |

```bash
./build/xor --width 12 --epochs 200 --lr 0.03 \
    --batch-size 2 --seed 7 --optimizer momentum
printf '3\nbad\n' | ./build/predict
```

The last command deliberately returns exit status 1. It reads standard input and leaves the checkpoint untouched.

## After the original requirements

- **Tensor work** — Run `./build/tensor_test`. Check the rank-three offset 82, squared sum 14, gradient [2, 4, 6], bias gradient [10, 4] and equal-score loss 0.693147. Repeated embedding ID 1 contributes twice, so its entry moves from 5 to 4.
- **Word prediction** — Run `make -s words`. Expect 4/4 held-out prompts correct and a loss near 0.0231 versus 3.2958 for the unigram baseline. Then try `./build/words the cats say`. The first choice is `meow` (97.60%).
- **Top five and sampling** — Run the three commands below. All three should rank `say` (50.38%) above `eat` (46.52%). The percentages cover the full vocabulary except padding, so the top five can total less than 100%. The default takes the highest score. Sampling can choose any token, including `<end>`. Each run retrains with the same initialization.

```bash
./build/words cats                      # cats say meow at night.
./build/words --sample --seed 42 cats   # cats eat fish for dinner.
./build/words --sample --seed 7 cats    # cats say meow at night.
```

- **Check the probabilities by hand** — Run `printf 'a\n' | ./build/words --code a`. The two possible next tokens are `a` and `<end>`. Their probabilities should add to 100% within rounding.
- **DOT extension** — Run `./build/demo --dot`. Look for both left and right edges from n0 to n1. The original text trace is already item 20.
- **If there is time** — Train on the submitted source with the command below. The continuation depends on the files, can repeat, and is not a correctness test.

```bash
cat src/*.cc examples/*.cc tests/*.cc | ./build/words --code --sample --seed 42 //
```

## Where each original item is checked

A bare line number refers to [tests/value_test.cc](../tests/value_test.cc). The other files are in [examples](../examples/). For example, to show the failed-load assertions, run `nl -ba tests/value_test.cc | sed -n '744,772p'`.

### Values and operations

| # | Where to look | Expected evidence |
|---:|---|---|
| 1 | 50, 859 and `demo --graph` | Tracked 3 and constant 2 start with zero gradients. Only the tracked value receives a gradient. |
| 2 | 56–71 | Addition gives 5. Each input receives gradient 1. |
| 3 | 156–164 | 5 minus 2 gives 3. Gradients are 1 and −1. |
| 4 | 89–97 | 4 times −2 gives −8. Gradients are −2 and 4. |
| 5 | 189–196 | 8 divided by 2 gives 4. Gradients are 0.5 and −2. |
| 6 | 149–154 | Negating 3 gives −3 and gradient −1. |
| 7 | `two_output_regression.cc`, check_square | The client squares [−2, 3] to [4, 9]. Gradients are [−4, 6]. |
| 8 | 235–272 | At 0, tanh has slope 1. At ±1, the slope is about 0.4200. |
| 9 | 276–314 | ReLU at −2, 0 and 3 has outputs 0, 0, 3 and slopes 0, 0, 1. |
| 10 | 317–365 | Test literals on both sides. At x = 4, x/2 + 2/x gives 2.5 and gradient 0.375. |

### Graph and backward pass

| # | Where to look | Expected evidence |
|---:|---|---|
| 11 | 121–133 and `demo 2 3` | Output 15, gradients 3 and 8. |
| 12 | 101–105 | Squaring 3 produces 9 and gradient 6. |
| 13 | 975–990, 1014 | Double the same square at x = 3. Output 18, intermediate gradient 2, input gradient 12. |
| 14 | 137–144 | For a = x² and z = ax + a at x = 2, z is 12 and the input gradient is 16. |
| 15 | 880–896 | Detaching one copy of 3 gives input gradient 3 instead of 6. |
| 16 | 369–381 | Change 2 to 3 and rebuild the square. Its input gradient changes from 4 to 6. |
| 17 | 121–133 | Two backward passes on the same graph both give 3 and 8. |
| 18 | 397–406 | At 2, the numerical and analytic slopes of x² + x agree with 5 within 0.000001. |
| 19 | 898–973 | Check all seven parameters. A mismatch and a forced exception both leave the parameters intact. |
| 20 | 975–1015 and `demo --graph` | Compare the entire text trace. Shared inputs have a single ID that occurs twice. |

### Modules

| # | Where to look | Expected evidence |
|---:|---|---|
| 21 | 441–455 | Linear maps [2, 3, −1] to [12, 25] with fixed weights and biases. |
| 22 | 457–468 | Weight gradients are [2, 3, −1] and [4, 6, −2]. |
| 23 | 457–468 | The two bias gradients are 1 and 2, entries four and eight in the parameter list. |
| 24 | 795–815 | Vector ReLU returns [0, 0, 3]. Weighting the last output by 2 gives gradients [0, 0, 2]. |
| 25 | 472–485 | Vector tanh returns 0 and tanh(1). Weighted gradients are 1 and about 0.8400. |
| 26 | 489–516 | Sequential agrees with applying the same three layers directly. |
| 27 | 492–516 | The first two layers are nested. Their composed output matches the flat calculation. |
| 28 | 528–549 | Three layer uses, two distinct parameter nodes. Shared gradients accumulate to 80 and 32. |
| 29 | 431–436 and `src/layers.cc`, Linear::forward | One input to a two-input layer throws invalid_argument for the wrong input count. |
| 30 | `two_output_regression.cc`, Square | A client-defined layer implements elementwise squaring and works inside Sequential. |

### Loss and training

| # | Where to look | Expected evidence |
|---:|---|---|
| 31 | 552–557 | Predictions [2, 4] and targets [1, 1] have MSE 5. |
| 32 | 558–560 | Prediction gradients are [1, 3]. |
| 33 | 563–580 | Weight 2 with gradient 4 and rate 0.1 becomes 1.6. |
| 34 | 569–580 | The unused parameter's old gradient 6 is cleared. Its value stays 3. |
| 35 | 818–845 | After two momentum steps the velocities are [6.8, −3.4] and parameters [0.92, −0.46]. |
| 36 | 583–607 | The two weight gradients average to −14 and the two bias gradients to −6. Rate 0.1 moves zero parameters to [1.4, 0.6]. |
| 37 | 610–637 | Batch sizes 2, 2, 1 give three updates. The last bias is 0.875. |
| 38 | 624–632 | All five distinct inputs appear exactly once in the order independently shuffled with seed 42. |
| 39 | `xor.cc`, read_options and main | Use the width-12 command. Epochs, rate, batch size, seed and momentum are supplied at runtime. |
| 40 | 633–637 | Batch losses 1, 0.25, 0.0625 with sizes 2, 2, 1 give weighted epoch loss 0.5125. |

### Data and end-to-end demonstrations

| # | Where to look | Expected evidence |
|---:|---|---|
| 41 | 640–655 | A headerless CSV with two inputs and two targets gives [1, 2] and [3, −1] in the first row. |
| 42 | 658–683 and bad CSV command | Ten bad rows include nonnumeric fields and wrong column counts. Each reports row 2. |
| 43 | 718–743 and regression then predict | Check exact weight round trip. The two executables independently predict 7 for input 3. |
| 44 | 744–772 | Loading 99 followed by an invalid bias leaves both old parameters at 2 and 1. |
| 45 | `linear_regression.cc` | From zero, 100 full-batch SGD steps at rate 0.1 fit y = 2x + 1. At step 20 the printed loss is already about 0.000133, below 0.001. |
| 46 | `predict.cc` and `predict.csv` | Run after regression. Inputs 3, 4 and 5 give 7, 9 and 11. |
| 47 | `xor.cc`, default run | The 2–8–1 network gets all four signs correct with final MSE below 0.05. |
| 48 | `xor.cc`, grid | Five labelled rows and columns. Opposite corners have matching signs. |
| 49 | `xor.cc`, width option | Rerun with width 12. Both Linear layers use the new width. |
| 50 | `two_output_regression.cc`, check_prediction | Three unseen pairs each have sum and difference errors below 0.01. |
