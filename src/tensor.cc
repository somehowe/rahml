export module rahml.tensor;

export import <new>;
import <array>;
import <concepts>;
import <cstddef>;
import <span>;
import <stdexcept>;
import <vector>;

export namespace rahml::tensor {

// concept that makes sure that this is either a double or a float for T
template <std::floating_point T, std::size_t NumDim>
class Tensor {
public:
    using Shape = std::array<std::size_t, NumDim>;

private:
    Shape shape_;
    std::vector<T> data_;

    // convert the coordinates into one index in data_
    std::size_t offset(const Shape &index) const {
        std::size_t pos = 0;

        for (std::size_t i = 0; i < NumDim; ++i) {
            if (index[i] >= shape_[i]) {
                throw std::out_of_range{
                    "tensor index out of range"
                };
            }

            pos = pos * shape_[i] + index[i];
        }

        return pos;
    }

public:
    explicit Tensor(Shape shape) : shape_{shape} {
        std::size_t count = 1;

        for (auto dim : shape_) {
            if (dim == 0) {
                throw std::invalid_argument{
                    "empty tensor dimension"
                };
            }

            if (dim > data_.max_size() / count) {
                throw std::length_error{"tensor too large"};
            }

            count *= dim;
        }

        data_.resize(count);
    }

    const Shape &shape() const {
        return shape_;
    }

    std::size_t numel() const {
        return data_.size();
    }

    std::span<T> values() {
        return data_;
    }

    std::span<const T> values() const {
        return data_;
    }

    template <std::integral... Index>
        requires (sizeof...(Index) == NumDim)
    T &operator()(Index... index) {
        return data_.at(offset({
            static_cast<std::size_t>(index)...
        }));
    }

    template <std::integral... Index>
        requires (sizeof...(Index) == NumDim)
    const T &operator()(Index... index) const {
        return data_.at(offset({
            static_cast<std::size_t>(index)...
        }));
    }
};

} // namespace rahml::tensor