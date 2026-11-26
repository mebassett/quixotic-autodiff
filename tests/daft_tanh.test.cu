#include "../daft_autodiff/daft_autodiff.h"
#include <cmath>
#include <cublas_v2.h>
#include <gtest/gtest.h>
#include <vector>

using namespace DA;

class DaftTanhTest : public testing::Test {
protected:
  cublasHandle_t cublasH;

  Function* f;
  vector<vector<float>> result;
  vector<vector<float>> resultGrad;

  void SetUp() override {
    cublasCreate(&cublasH);

    f = new Function(&cublasH);
    f->addOp(Operation::weightsMatrix("z", 2, 2));
    f->addOp(Operation::tanh("f", "z", 2, 2));
    f->compile();
  }
  void TearDown() override {
    cublasDestroy(cublasH);
    delete f;
  }
};

TEST_F(DaftTanhTest, DaftTanhComputeAndGrad) {
  f->setValue("z", {{500, -500, 0.5, -1}});
  f->compute();
  f->computeGrad("f");
  vector<vector<float>> resultVec;
  f->getValue("f", &resultVec);
  f->getGrad("z", &resultGrad);

  // tanh saturates to +/-1 for large magnitudes
  float values[4] = {std::tanh(500.0f), std::tanh(-500.0f), std::tanh(0.5f),
                     std::tanh(-1.0f)};
  float grads[4];
  for (int i = 0; i < 4; i++)
    grads[i] = 1.0f - values[i] * values[i]; // d/dx tanh(x) = 1 - tanh(x)^2

  for (int i = 0; i < 4; i++) {
    EXPECT_FLOAT_EQ(resultVec[0][i], values[i]) << "tanh compute (" << i << ")";
    EXPECT_FLOAT_EQ(resultGrad[0][i], grads[i]) << "z grad (" << i << ")";
  }
  EXPECT_EQ(resultVec[0][0], 1.0f) << "tanh should saturate to 1";
  EXPECT_EQ(resultVec[0][1], -1.0f) << "tanh should saturate to -1";
}

class DaftBatchTanhTest : public testing::Test {
protected:
  cublasHandle_t cublasH;
  Function* f;

  void SetUp() override {
    cublasCreate(&cublasH);
    f = new Function(&cublasH);

    // Add 6x1 matrix input and apply tanh
    f->addOp(Operation::column("input", 6));
    f->addOp(Operation::tanh("tanh", "input", 6, 1));
    f->compile(5); // Compile for batch size of 5
  }

  void TearDown() override {
    cublasDestroy(cublasH);
    delete f;
  }
};

TEST_F(DaftBatchTanhTest, BatchTanhCompute) {
  // Set 5 different 6x1 input matrices for batch processing
  vector<vector<float>> inputMatrices = {
      {2.0, -1.0, 0.5, -3.0, 1.5, -0.1}, // batch 0: mix of positive/negative
      {-2.0, -4.0, -1.0, -0.5, -10.0, -0.01}, // batch 1: all negative
      {5.0, 3.0, 1.0, 2.5, 0.1, 8.0},         // batch 2: all positive
      {0.0, -0.0, 1.0, -1.0, 100.0, -100.0},  // batch 3: zeros and extremes
      {0.25, -0.25, 4.0, -4.0, 0.75, -0.75}   // batch 4: small values
  };

  f->setValue("input", inputMatrices);
  f->compute();

  // Get results and verify tanh computation
  vector<vector<float>> results;
  f->getValue("tanh", &results);

  // tanh is odd: tanh(-x) = -tanh(x), and it saturates to +/-1
  for (int batch = 0; batch < 5; batch++) {
    for (int elem = 0; elem < 6; elem++) {
      EXPECT_FLOAT_EQ(results[batch][elem],
                      std::tanh(inputMatrices[batch][elem]))
          << "Batch tanh compute batch " << batch << ", element " << elem;
    }
  }

  // Saturation, zero, and oddness checks
  EXPECT_EQ(results[3][0], 0.0f) << "tanh(0) should be 0";
  EXPECT_FLOAT_EQ(results[3][4], 1.0f) << "tanh(100) should saturate to 1";
  EXPECT_FLOAT_EQ(results[3][5], -1.0f) << "tanh(-100) should saturate to -1";
  EXPECT_FLOAT_EQ(results[0][1], -results[2][2])
      << "tanh should be odd: tanh(-1) == -tanh(1)";
}

// d/dx tanh(x) = 1 - tanh(x)^2, applied elementwise across the batch
TEST_F(DaftBatchTanhTest, BatchTanhComputeAndGrad) {
  vector<vector<float>> inputMatrices = {{2.0, -1.0, 0.5, -3.0, 1.5, -0.1},
                                         {-2.0, -4.0, -1.0, -0.5, -10.0, -0.01},
                                         {5.0, 3.0, 1.0, 2.5, 0.1, 8.0},
                                         {0.0, -0.0, 1.0, -1.0, 100.0, -100.0},
                                         {0.25, -0.25, 4.0, -4.0, 0.75, -0.75}};

  f->setValue("input", inputMatrices);
  f->compute();
  f->computeGrad("tanh");
  vector<vector<float>> gradResults;
  f->getGrad("input", &gradResults);

  // d/dx tanh(x) = 1 - tanh(x)^2
  for (int batch = 0; batch < 5; batch++) {
    for (int elem = 0; elem < 6; elem++) {
      float t = std::tanh(inputMatrices[batch][elem]);
      EXPECT_FLOAT_EQ(gradResults[batch][elem], 1.0f - t * t)
          << "Batch tanh gradient batch " << batch << ", element " << elem;
    }
  }
}
