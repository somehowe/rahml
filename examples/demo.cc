import rahml;
import <iostream>;
import <string>;

int main(int argc, char *argv[]) {
    // Demonstrate selective gradient tracking (choosing which variables
    // we want to calculate gradients for) and gradient accumulation (when var
    // is used multiple times).
    // f(x) = x^2 + c*x^2, where x = 3 and c = 2 is a constant.
    // Expect f(x) = 27, x.grad() = 18, and c.grad() to remain zero.
    if (argc == 2 && std::string{argv[1]} == "--graph") {
        rahml::Value x{3.0};
        auto c = rahml::Value::constant(2.0);

        std::cout << "tracked x = " << x.data()
                << ", grad = " << x.grad() << '\n';

        std::cout << "constant c = " << c.data()
                << ", grad = " << c.grad() << '\n';

        auto a = x * x;
        auto result = a + c * a;

        result.backward();

        std::cout << "result = " << result.data()
                << ", x.grad = " << x.grad() << '\n';

        return 0;
    }
    if (argc != 3) {
        // need 2 values (the other 1 is the program name)
        std::cerr << "Usage: " << argv[0] << " <num1> <num2>" << std::endl;
        return 1;
    }
    double x_input;
    double y_input;
    try {
        x_input = std::stod(argv[1]);
        y_input = std::stod(argv[2]);
    } catch (std::invalid_argument &) {
        std::cerr << "Usage: " << argv[0] << " <num1> <num2>" << std::endl;
        return 1;
    } catch (std::out_of_range &) {
        std::cerr << "Usage: number in incorrect range for a double\n";
        return 1;
    }
    rahml::Value x{x_input};
    rahml::Value y{y_input};
    rahml::Value result = (x + y) * y;
    result.backward();
    std::cout << "result = " << result.data() << std::endl;
    std::cout << "x.grad = " << x.grad() << std::endl;
    std::cout << "y.grad = " << y.grad() << std::endl;
}
