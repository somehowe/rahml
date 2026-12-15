import rahml.tensor;
import <cassert>;
import <iostream>;
import <span>;
import <stdexcept>;

using rahml::tensor::Tensor;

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
}