#include "Layer.h"
#include "Node.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

// ---------- Tiny test helpers ----------
static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (cond) { ++g_passed; }                                          \
        else {                                                             \
            ++g_failed;                                                    \
            std::cerr << "FAIL  " << __func__ << " (line " << __LINE__     \
                      << "): " #cond "\n";                                 \
        }                                                                  \
    } while (0)

static bool approx(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) < eps;
}

// ---------- Activation functions for testing ----------
static double identity(double x) { return x; }
static double relu(double x) { return x > 0.0 ? x : 0.0; }
static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ======================================================
// Node tests
// ======================================================

void testNodeAggregateInit() {
    Node n{ { 0.5, -1.0 }, 0.25, identity };

    CHECK(n.weightsIn.size() == 2);
    CHECK(approx(n.weightsIn[0], 0.5));
    CHECK(approx(n.weightsIn[1], -1.0));
    CHECK(approx(n.bias, 0.25));
    CHECK(n.activation == identity);
}

void testNodeActivationCallable() {
    Node n{ {}, 0.0, relu };

    CHECK(approx(n.activation(3.0), 3.0));
    CHECK(approx(n.activation(-2.0), 0.0));

    n.activation = sigmoid;
    CHECK(approx(n.activation(0.0), 0.5));
}

void testNodeCopyIsIndependent() {
    Node a{ { 1.0, 2.0 }, 1.0, identity };
    Node b = a;

    b.weightsIn[0] = 99.0;
    b.bias = -5.0;

    CHECK(approx(a.weightsIn[0], 1.0));
    CHECK(approx(a.bias, 1.0));
}

// ======================================================
// Layer tests
// ======================================================

void testEmptyLayerReturnsEmptyOutput() {
    Layer layer(std::vector<Node>{});
    std::vector<double> out = layer.CalculateOutput({});

    CHECK(out.empty());
}

void testSingleNodeWeightedSum() {
    // 2*4 + 3*5 + 1 = 24
    Layer layer({ Node{ { 2.0, 3.0 }, 1.0, identity } });
    std::vector<double> out = layer.CalculateOutput({ 4.0, 5.0 });

    CHECK(out.size() == 1);
    if (out.size() == 1) CHECK(approx(out[0], 24.0));
}

void testMultipleNodesProduceOneOutputEach() {
    Layer layer({
        Node{ { 1.0, 0.0 }, 0.0, identity },   // picks input 0
        Node{ { 0.0, 1.0 }, 0.0, identity },   // picks input 1
        Node{ { 1.0, 1.0 }, 10.0, identity },  // sum + 10
        });
    std::vector<double> out = layer.CalculateOutput({ 3.0, 7.0 });

    CHECK(out.size() == 3);
    if (out.size() == 3) {
        CHECK(approx(out[0], 3.0));
        CHECK(approx(out[1], 7.0));
        CHECK(approx(out[2], 20.0));
    }
}

void testBiasOnly() {
    Layer layer({ Node{ { 0.0, 0.0 }, 2.5, identity } });
    std::vector<double> out = layer.CalculateOutput({ 100.0, -100.0 });

    CHECK(out.size() == 1);
    if (out.size() == 1) CHECK(approx(out[0], 2.5));
}

void testReluActivationApplied() {
    // 1*2 + (-5) = -3 -> relu -> 0
    Layer layer({ Node{ { 1.0 }, -5.0, relu } });
    std::vector<double> out = layer.CalculateOutput({ 2.0 });

    CHECK(out.size() == 1);
    if (out.size() == 1) CHECK(approx(out[0], 0.0));
}

void testSigmoidActivationApplied() {
    // weighted sum 0 -> sigmoid -> 0.5
    Layer layer({ Node{ { 1.0, -1.0 }, 0.0, sigmoid } });
    std::vector<double> out = layer.CalculateOutput({ 4.0, 4.0 });

    CHECK(out.size() == 1);
    if (out.size() == 1) CHECK(approx(out[0], 0.5));
}

void testNullActivationPassesThrough() {
    Layer layer({ Node{ { 2.0 }, 1.0, nullptr } });
    std::vector<double> out = layer.CalculateOutput({ 3.0 });

    CHECK(out.size() == 1);
    if (out.size() == 1) CHECK(approx(out[0], 7.0));
}

void testInputSizeMismatchThrows() {
    Layer layer({ Node{ { 1.0, 1.0 }, 0.0, identity } });

    bool threw = false;
    try {
        layer.CalculateOutput({ 1.0 });   // 1 input, node expects 2
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void testRepeatedCallsAreConsistent() {
    Layer layer({ Node{ { 0.5 }, 0.0, identity } });

    std::vector<double> first = layer.CalculateOutput({ 8.0 });
    std::vector<double> second = layer.CalculateOutput({ 8.0 });

    CHECK(first == second);
}

// ======================================================

int main() {
    testNodeAggregateInit();
    testNodeActivationCallable();
    testNodeCopyIsIndependent();

    testEmptyLayerReturnsEmptyOutput();
    testSingleNodeWeightedSum();
    testMultipleNodesProduceOneOutputEach();
    testBiasOnly();
    testReluActivationApplied();
    testSigmoidActivationApplied();
    testNullActivationPassesThrough();
    testInputSizeMismatchThrows();
    testRepeatedCallsAreConsistent();

    std::cout << g_passed << " checks passed, " << g_failed << " failed\n";
    return g_failed == 0 ? 0 : 1;
}