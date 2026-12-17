CXX := g++-15.2.0
CXXFLAGS := -std=c++20 -fmodules-ts -Wall -Wextra -Wpedantic -g

RAHML_OBJS := build/rahml.o build/autograd.o build/layers.o build/training.o \
			  build/csv.o build/weights.o build/trace.o

.PHONY: all run clean test regression xor predict client words

all: build/demo build/tensor.o build/words

build:
	mkdir -p build

build/headers.stamp: Makefile | build
	$(CXX) $(CXXFLAGS) -x c++-system-header -c iostream memory vector \
		utility cassert unordered_set algorithm string cmath stdexcept \
		cstddef random span istream sstream fstream ostream limits \
		unordered_map new array concepts
	touch build/headers.stamp

build/tensor.o: src/tensor.cc build/headers.stamp
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/tensor_test: tests/tensor_test.cc build/tensor.o
	$(CXX) $(CXXFLAGS) $^ -o $@

build/words: examples/words.cc build/tensor.o
	$(CXX) $(CXXFLAGS) -O2 $^ -o $@

build/rahml.o: src/rahml.cc build/headers.stamp
	$(CXX) $(CXXFLAGS) -c src/rahml.cc -o build/rahml.o

build/autograd.o: src/autograd.cc build/rahml.o
	$(CXX) $(CXXFLAGS) -c src/autograd.cc -o build/autograd.o

build/trace.o: src/trace.cc build/rahml.o
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/layers.o: src/layers.cc build/rahml.o
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/training.o: src/training.cc build/rahml.o
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/csv.o: src/csv.cc build/rahml.o
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/weights.o: src/weights.cc build/rahml.o
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/demo: examples/demo.cc $(RAHML_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

build/test: tests/value_test.cc $(RAHML_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

build/linear_regression: examples/linear_regression.cc $(RAHML_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

build/predict: examples/predict.cc $(RAHML_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

build/client: examples/two_output_regression.cc $(RAHML_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

build/xor: examples/xor.cc $(RAHML_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

words: build/words
	./build/words

xor: build/xor
	./build/xor

regression: build/linear_regression
	./build/linear_regression

predict: build/predict
	./build/predict < examples/predict.csv

client: build/client
	./build/client

run: build/demo
	./build/demo 2 3

test: build/test build/tensor_test
	./build/test
	./build/tensor_test

clean:
	rm -rf build gcm.cache
