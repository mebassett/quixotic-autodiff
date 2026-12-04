#include "../daft_autodiff/daft_autodiff.h"
#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

using namespace DA;

// Double-precision reference softmax (max-subtracted for stability).
static vector<double> refSoftmax(const vector<float>& x) {
  double m = *max_element(x.begin(), x.end());
  vector<double> out(x.size());
  double denom = 0.0;
  for (size_t i = 0; i < x.size(); i++) {
    out[i] = exp((double)x[i] - m);
    denom += out[i];
  }
  for (auto& v : out)
    v /= denom;
  return out;
}

class DaftSoftmaxTest : public testing::Test {
protected:
  cublasHandle_t cublasH;

  Function* f;
  vector<vector<float>> result;
  vector<vector<float>> resultGrad;

  void SetUp() override {
    cublasCreate(&cublasH);

    f = new Function(&cublasH);
    f->addOp(Operation::weightsMatrix("z", 2, 2));
    f->addOp(Operation::softmax("f", "z", 4));
    f->compile();
  }
  void TearDown() override {
    cublasDestroy(cublasH);
    delete f;
  }
};

TEST_F(DaftSoftmaxTest, DaftSoftmaxComputeAndGrad) {
  f->setValue("z", {{500, -500, 0.5, -1}});
  f->compute();
  f->computeGrad("f");
  vector<vector<float>> resultVec;
  f->getValue("f", &resultVec);
  f->getGrad("z", &resultGrad);

  // softmax saturates: the largest logit (500) takes all the mass
  float values[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 4; i++) {
    EXPECT_NEAR(resultVec[0][i], values[i], 1e-6)
        << "softmax compute (" << i << ")";
  }

  // With the default all-ones seed, dL/dx_i = s_i * (1 - sum_j s_j) = 0,
  // since the softmax output sums to 1.
  for (int i = 0; i < 4; i++) {
    EXPECT_NEAR(resultGrad[0][i], 0.0f, 1e-5) << "z grad (" << i << ")";
  }
}

TEST_F(DaftSoftmaxTest, DaftSoftmaxModerateComputeAndGrad) {
  vector<float> input = {1.0f, 2.0f, 3.0f, 0.0f};
  f->setValue("z", {input});
  f->compute();
  f->computeGrad("f");
  vector<vector<float>> resultVec;
  f->getValue("f", &resultVec);
  f->getGrad("z", &resultGrad);

  vector<double> expected = refSoftmax(input);
  double sum = 0.0;
  for (int i = 0; i < 4; i++) {
    sum += resultVec[0][i];
    EXPECT_NEAR(resultVec[0][i], expected[i], 1e-5)
        << "softmax compute (" << i << ")";
    EXPECT_GE(resultVec[0][i], 0.0f) << "softmax output must be non-negative";
    EXPECT_LE(resultVec[0][i], 1.0f) << "softmax output must be <= 1";
    EXPECT_NEAR(resultGrad[0][i], 0.0f, 1e-5)
        << "z grad with unit seed must be ~0 (" << i << ")";
  }
  EXPECT_NEAR(sum, 1.0, 1e-5) << "softmax outputs must sum to 1";
}

class DaftBatchSoftmaxTest : public testing::Test {
protected:
  cublasHandle_t cublasH;
  Function* f;

  void SetUp() override {
    cublasCreate(&cublasH);
    f = new Function(&cublasH);

    // 6-element input vector, softmax over the whole vector
    f->addOp(Operation::column("input", 6));
    f->addOp(Operation::softmax("sm", "input", 6));
    f->compile(5); // Compile for batch size of 5
  }

  void TearDown() override {
    cublasDestroy(cublasH);
    delete f;
  }
};

TEST_F(DaftBatchSoftmaxTest, BatchSoftmaxCompute) {
  // 5 different 6-element input vectors for batch processing
  vector<vector<float>> inputMatrices = {
      {2.0, -1.0, 0.5, -3.0, 1.5, -0.1},      // batch 0: mixed
      {-2.0, -4.0, -1.0, -0.5, -10.0, -0.01}, // batch 1: all negative
      {5.0, 3.0, 1.0, 2.5, 0.1, 8.0},         // batch 2: all positive
      {0.0, -0.0, 1.0, -1.0, 100.0, -100.0},  // batch 3: zeros and extremes
      {9.0, 6.0, 7.5, 4.0, 8.5, 6.9}          // batch 4: batch 0 shifted by +7
  };

  f->setValue("input", inputMatrices);
  f->compute();

  vector<vector<float>> results;
  f->getValue("sm", &results);

  // Values, range, and row sums
  for (int batch = 0; batch < 5; batch++) {
    vector<double> expected = refSoftmax(inputMatrices[batch]);
    double sum = 0.0;
    for (int elem = 0; elem < 6; elem++) {
      sum += results[batch][elem];
      EXPECT_NEAR(results[batch][elem], expected[elem], 1e-5)
          << "Batch softmax compute batch " << batch << ", element " << elem;
      EXPECT_GE(results[batch][elem], 0.0f)
          << "softmax output must be non-negative (batch " << batch << ", "
          << elem << ")";
      EXPECT_LE(results[batch][elem], 1.0f)
          << "softmax output must be <= 1 (batch " << batch << ", " << elem
          << ")";
    }
    EXPECT_NEAR(sum, 1.0, 1e-5)
        << "Batch softmax outputs must sum to 1 (batch " << batch << ")";
  }

  // Saturation: 100 dominates the rest of batch 3
  EXPECT_NEAR(results[3][4], 1.0f, 1e-5) << "softmax(100) should saturate to 1";
  for (int elem = 0; elem < 6; elem++) {
    if (elem != 4)
      EXPECT_NEAR(results[3][elem], 0.0f, 1e-6)
          << "non-max logits in batch 3 should be ~0 (element " << elem << ")";
  }

  // Shift invariance: softmax(x + c) == softmax(x)
  for (int elem = 0; elem < 6; elem++) {
    EXPECT_NEAR(results[4][elem], results[0][elem], 1e-5)
        << "softmax must be invariant to constant shifts (element " << elem
        << ")";
  }
}

// With the default all-ones seed, dL/dx_i = s_i * (1 - sum_j s_j) = 0.
TEST_F(DaftBatchSoftmaxTest, BatchSoftmaxComputeAndGrad) {
  vector<vector<float>> inputMatrices = {
      {2.0, -1.0, 0.5, -3.0, 1.5, -0.1},      // batch 0: mixed
      {-2.0, -4.0, -1.0, -0.5, -10.0, -0.01}, // batch 1: all negative
      {5.0, 3.0, 1.0, 2.5, 0.1, 8.0},         // batch 2: all positive
      {0.0, -0.0, 1.0, -1.0, 100.0, -100.0},  // batch 3: zeros and extremes
      {0.25, -0.25, 4.0, -4.0, 0.75, -0.75}   // batch 4: small values
  };

  f->setValue("input", inputMatrices);
  f->compute();
  f->computeGrad("sm");
  vector<vector<float>> gradResults;
  f->getGrad("input", &gradResults);

  for (int batch = 0; batch < 5; batch++) {
    double sum = 0.0;
    for (int elem = 0; elem < 6; elem++) {
      sum += gradResults[batch][elem];
      EXPECT_NEAR(gradResults[batch][elem], 0.0f, 1e-5)
          << "Batch softmax gradient with unit seed must be ~0 (batch " << batch
          << ", element " << elem << ")";
    }
    EXPECT_NEAR(sum, 0.0, 1e-5)
        << "input gradient rows must sum to 0 (batch " << batch << ")";
  }
}

// Non-uniform upstream seed: dL/dx_i = s_i * (d_i - sum_j s_j * d_j).
TEST_F(DaftBatchSoftmaxTest, BatchSoftmaxGradWithCustomSeed) {
  vector<vector<float>> inputMatrices = {
      {2.0, -1.0, 0.5, -3.0, 1.5, -0.1},      // batch 0: mixed
      {-2.0, -4.0, -1.0, -0.5, -10.0, -0.01}, // batch 1: all negative
      {5.0, 3.0, 1.0, 2.5, 0.1, 8.0},         // batch 2: all positive
      {0.0, -0.0, 1.0, -1.0, 100.0, -100.0},  // batch 3: zeros and extremes
      {0.25, -0.25, 4.0, -4.0, 0.75, -0.75}   // batch 4: small values
  };

  f->setValue("input", inputMatrices);
  f->compute();

  vector<vector<float>> results;
  f->getValue("sm", &results);

  // Non-trivial seed, distinct per batch and element
  const int batchSize = 5;
  const int cols = 6;
  vector<float> hSeed(batchSize * cols);
  for (int batch = 0; batch < batchSize; batch++) {
    for (int elem = 0; elem < cols; elem++) {
      hSeed[batch * cols + elem] = 1.0f + 0.5f * batch + 0.25f * elem;
    }
  }
  float* dSeed = nullptr;
  cudaMalloc(&dSeed, hSeed.size() * sizeof(float));
  cudaMemcpy(dSeed, hSeed.data(), hSeed.size() * sizeof(float),
             cudaMemcpyHostToDevice);
  f->computeGrad("sm", dSeed);
  cudaFree(dSeed);

  vector<vector<float>> gradResults;
  f->getGrad("input", &gradResults);

  for (int batch = 0; batch < batchSize; batch++) {
    // c = sum_j s_j * d_j
    double c = 0.0;
    for (int j = 0; j < cols; j++) {
      c += (double)results[batch][j] * hSeed[batch * cols + j];
    }
    double gradSum = 0.0;
    for (int i = 0; i < cols; i++) {
      double expected =
          (double)results[batch][i] * ((double)hSeed[batch * cols + i] - c);
      gradSum += gradResults[batch][i];
      EXPECT_NEAR(gradResults[batch][i], expected, 1e-5)
          << "Batch softmax gradient (batch " << batch << ", element " << i
          << ")";
    }
    EXPECT_NEAR(gradSum, 0.0, 1e-5)
        << "input gradient rows must sum to 0 (batch " << batch << ")";
  }
}
