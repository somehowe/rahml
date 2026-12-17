import rahml.tensor;
import <cassert>;
import <iostream>;
import <span>;
import <stdexcept>;
import <cmath>;
import <cstddef>;

using rahml::tensor::Tensor;
using rahml::tensor::Variable;

int main() {
    // a scalar has no dimensions but still holds one number
    Tensor<double, 0> scalar{{}};
    scalar() = 5;

    assert(scalar.numel() == 1);
    assert(scalar.values()[0] == 5);

    // changing the copy should leave the original alone
    Tensor<double, 2> m{{2, 3}};
    m(1, 2) = 7;

    // this is just the default copy ctor
    auto copy = m;
    copy(1, 2) = 8;

    assert(m(1, 2) == 7);
    assert(copy.values()[5] == 8);

    // skip two slices, three rows and four columns
    Tensor<float, 3> x{{3, 5, 6}};
    x(2, 3, 4) = 42;

    assert(x.numel() == 90);
    // 2 slices of 5*6 elements + 3 rows of 6 elements + 4 columns
    // flat index = 2*(5*6) + 3*6 + 4 = 60 + 18 + 4 = 82
    assert(x.values()[82] == 42);

    std::cout << "x(2, 3, 4) -> flat[82] = "
              << x.values()[82] << " (expected 42)\n";

    // row 5 would land at flat index 30, inside the next slice
    try {
        x(0, 5, 0) = 99;
        assert(false);
    } catch (const std::out_of_range &) {
        // expected
    }

    // a dimension of size zero is invalid
    try {
        Tensor<float, 2> empty{{3, 0}};
        assert(false);
    } catch (const std::invalid_argument &) {
        // expected
    }

    std::cout << "tensor storage tests passed\n";
    

    // test multiplication:
    // m and copy have different values at (1, 2)
    const auto product = m * copy;

    // make sure they do 8 * 7
    assert(product(1, 2) == 56);

    // same number of elements, different shapes
    try {
        Tensor<double, 2> other{{3, 2}};

        // void for saying we don't need the result
        (void)(m * other);
        assert(false);
    } catch (const std::invalid_argument &) {
        // expected
    }

    // testing summing and hadamard product with dot product
    Tensor<double, 1> v{{3}};

    v(0) = 1;
    v(1) = 2;
    v(2) = 3;

    const auto squares = v * v;

    assert(squares(0) == 1);
    assert(squares(1) == 4);
    assert(squares(2) == 9);

    const auto loss = squares.sum();

    assert(loss.numel() == 1);
    assert(loss() == 14);

    std::cout << "sum([1, 2, 3] squared) = "
              << loss() << " (expected 14)\n";
    // x has one nonzero element, 42
    const auto total = (x * x).sum();

    assert(total() == 1764);


    // test forward and backward propagation for L = sum(w * w).
    // since w is used twice, gradients must accumulate to give dL/dw = 2w.
    // v already contains [1, 2, 3]
    Variable<double, 1> w{v};

    const auto objective = (w * w).sum();

    objective.backward();

    const auto &g = w.grad();

    assert(objective.item() == 14);
    assert(g(0) == 2 && g(1) == 4 && g(2) == 6);

    std::cout << "gradient = [" << g(0) << ", " << g(1)
              << ", " << g(2) << "] (expected [2, 4, 6])\n";

    // a second pass should give the same result
    objective.backward();

    assert(g(0) == 2 && g(1) == 4 && g(2) == 6);

    // what if we test higher powers:
    // shared intermediate, d/dw of w^4 is 4*w^3
    const auto a = w * w;

    (a * a).sum().backward();

    assert(g(0) == 4 && g(1) == 32 && g(2) == 108);

    // two examples, each with three features
    Tensor<double, 2> batch{{2, 3}};
    batch(0, 0) = 1;
    batch(0, 2) = 1;
    batch(1, 1) = 1;
    batch(1, 2) = 1;

    Tensor<double, 2> weights{{3, 2}};
    weights(0, 0) = 1;
    weights(1, 1) = 2;
    weights(2, 0) = 1;
    weights(2, 1) = 1;

    const auto scores = batch.matmul(weights);

    assert(scores.shape()[0] == 2 && scores.shape()[1] == 2);
    assert(scores(0, 0) == 2 && scores(0, 1) == 1);
    assert(scores(1, 0) == 1 && scores(1, 1) == 3);

    try {
        (void)batch.matmul(batch);
        assert(false);
    } catch (const std::invalid_argument &) {
        // (2 x 3) times (2 x 3) is invalid
    }

    // test differentiation through matrix multiplication
    Variable<double, 2> inputs{batch};
    Variable<double, 2> params{weights};

    const auto y = inputs.matmul(params);
    const auto energy = (y * y).sum();

    energy.backward();

    assert(energy.item() == 15);

    const auto &dx = inputs.grad();
    const auto &dw = params.grad();

    assert(dx(0, 0) == 4 && dx(0, 1) == 4 && dx(0, 2) == 6);
    assert(dx(1, 0) == 2 && dx(1, 1) == 12 && dx(1, 2) == 8);

    assert(dw(0, 0) == 4 && dw(0, 1) == 2);
    assert(dw(1, 0) == 2 && dw(1, 1) == 6);
    assert(dw(2, 0) == 6 && dw(2, 1) == 8);

    std::cout << "last row of dW = [" << dw(2, 0) << ", "
              << dw(2, 1) << "] (expected [6, 8])\n";
    

    // add a bias to each output neuron 
    // [1 -1]
    Tensor<double, 1> b{{2}};
    b(0) = 1;
    b(1) = -1;

    Variable<double, 1> bias{b};

    // y is [2 1]
    //      [1 3]
    const auto z = y.add_bias(bias);
    const auto before = (z * z).sum();
    // z should be [3 0]
    //             [2 2]
    // so before should be 17

    before.backward();

    assert(z.data()(0, 0) == 3 && z.data()(0, 1) == 0);
    assert(z.data()(1, 0) == 2 && z.data()(1, 1) == 2);

    assert(before.item() == 17);

    // both training examples contribute to the bias
    assert(bias.grad()(0) == 10 && bias.grad()(1) == 4);

    // X = [[1, 0, 1],
    //      [0, 1, 1]]
    //
    // W = [[1, 0], 
    //      [0, 2],
    //      [1, 1]]
    //
    // Y = XW = [[2, 1],
    //           [1, 3]]
    // backpropagate through Y = XW, where dL/dW = X^T * dL/dY.
    // since L = sum(Z * Z) and Z = Y + bias, dL/dY = 2Z = [[6, 0], [4, 4]].
    // the third input feature is 1 for both training examples, so:
    // dL/dW(2, 0) = 1*6 + 1*4 = 10
    // dL/dW(2, 1) = 1*0 + 1*4 = 4
    assert(params.grad()(2, 0) == 10 && params.grad()(2, 1) == 4);

    std::cout << "bias gradient = [" << bias.grad()(0) << ", "
              << bias.grad()(1) << "] (expected [10, 4])\n";

    try {
        (void)y.add_bias(w); // not a valid bias
        assert(false);
    } catch (const std::invalid_argument &) {
        // w has three entries but y only has two columns
    }

    // tanh test
    {
        // apply tanh to an independent vector
        Tensor<double, 1> data{{2}};
        data(1) = 2;

        Variable<double, 1> x{data};
        const auto y = x.tanh();

        y.sum().backward();

        // tanh(0) = 0 and its derivative at 0 is 1
        assert(y.data()(0) == 0);
        assert(x.grad()(0) == 1);

        // check a nonzero input too
        assert(std::abs(y.data()(1) - 0.96402758) < 1e-7);
        assert(std::abs(x.grad()(1) - 0.07065082) < 1e-7);

        std::cout << "tanh(2) = " << y.data()(1)
                  << ", derivative = " << x.grad()(1)
                  << " (expected 0.964028, 0.0706508)\n";
    }

    // test embedding lookup, gradient accumulation for repeated word IDs,
    // and an SGD update to the embedding table.
    {
        Tensor<double, 2> data{{3, 1}};
        data(1, 0) = 5;
        data(2, 0) = 9;
        // 3 words in vocab [0, 5, 9]

        // make table trainable
        Variable<double, 2> table{data};

        // 2 training examples, context length of 2 (think of them as words)
        const std::size_t ids[]{1, 2, 1, 0};

        // [[5, 9], [5, 0]] expected
        const auto x = table.embedding(ids, 2);

        assert(x.data()(0, 0) == 5);
        assert(x.data()(0, 1) == 9);

        // L = 19 each occurence contributes grad of one
        x.sum().backward();

        // word 1 appeared twice
        assert(table.grad()(1, 0) == 2);

        // do the updates with learning parameter of 1/2
        table.step(0.5);

        // 5 - 0.5 * 2 = 4
        assert(table.data()(1, 0) == 4);
    }

    // equal scores give each word probability 1/2
    {
        Tensor<double, 2> data{{2, 2}};
        for (double &v : data.values()) v = 1000;

        Variable<double, 2> scores{data};
        const std::size_t targets[]{0, 1};
        const auto loss = scores.cross_entropy(targets);
        loss.backward();

        assert(std::abs(loss.item() - std::log(2.0)) < 1e-10);
        assert(scores.grad()(0, 0) == -0.25);
        assert(scores.grad()(1, 0) == 0.25);

        std::cout << "equal scores, loss = " << loss.item()
                  << " (expected 0.693147)\n";
    }
}