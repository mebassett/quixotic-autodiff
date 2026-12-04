#include "daft_autodiff.h"
#include "daft_error.h"
#include "daft_kernels.cuh"
#include "daft_softmax.h"

using namespace DA;

namespace DA {

Operation Operation::softmax(string name, string target, uint cols) {
  BasicConfig config = {.target{target}};
  return {.opType = OperationType::Softmax,
          .workingSize = 1,
          .resultSize = cols,
          .gradSize = cols,
          .rows = 1,
          .cols = cols,
          .name{name},
          .config{(BasicConfig){.target{target}}}};
}

void Softmax_computeGrad(Function* f, float* seed, Operation& op) {
  BasicConfig opConfig = get<BasicConfig>(op.config);
  float* d_result = f->getResult(op.name);
  float* d_grad = f->getGrad(op.name);
  float* d_innerproduct = f->getWorkingMemory(op.name);

  float alpha = 1;
  float beta = 0;

  cublasErrCk(cublasSgemvStridedBatched(
      *(f->cublasH), CUBLAS_OP_N, 1, op.cols, &alpha, seed, 1, op.cols,
      d_result, 1, op.cols, &beta, d_innerproduct, 1, 1, f->batchSize));

  dim3 bd(64, 1, 16);
  dim3 gd(ceil(op.cols / 64.0), 1, ceil(f->batchSize / 16.0));

  doSoftmaxGrad<<<gd, bd>>>(op.cols, seed, d_result, d_innerproduct, d_grad,
                            f->batchSize);
  cudaErrCk(cudaPeekAtLastError());

  f->computeGrad(opConfig.target, d_grad);
}

void Softmax_compute(Function* f, Operation& op) {
  BasicConfig opConfig = get<BasicConfig>(op.config);
  float* d_col = f->getResult(opConfig.target);
  float* d_result = f->getResult(op.name);

  dim3 bd(1024);
  dim3 gd(ceil(f->batchSize / 1024.0));

  doSoftmax<<<gd, bd>>>(op.cols, d_col, d_result, f->batchSize);
  cudaErrCk(cudaPeekAtLastError());
}

} // namespace DA
