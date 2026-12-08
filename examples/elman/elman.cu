#include <cublas_v2.h>

#include "../../daft_autodiff/daft_autodiff.h"

using namespace std;
using namespace DA;

int INPUT_SPACE =
    26 + 26 +
    14; // 26 latin chars, upper and lower case, plus 14 puncation marks.

int HIDDEN_SPACE = 12; // ???

int main() {

  cublasHandle_t cublasH;
  cublasCreate(&cublasH);

  Function f = Function(&cublasH);

  f.addOp(Operation::column("charInput1", INPUT_SPACE));
  f.addOp(Operation::column("hidden1", HIDDEN_SPACE));

  f.addOp(
      Operation::weightsMatrix("hidden_hidden_U1", HIDDEN_SPACE, HIDDEN_SPACE));
  f.addOp(
      Operation::weightsMatrix("hidden_input_Wx1", INPUT_SPACE, HIDDEN_SPACE));

  f.addOp(Operation::matrixProduct("U1_h", "hidden_hidden_U1", "hidden1",
                                   HIDDEN_SPACE, HIDDEN_SPACE, 1));

  f.addOp(Operation::matrixProduct("Wx1_x", "hidden_input_Wx1", "charInput1",
                                   INPUT_SPACE, HIDDEN_SPACE, 1));

  f.addOp(
      Operation::add("hidden_preactivation", "U1_h", "Wx1_x", HIDDEN_SPACE, 1));

  f.addOp(Operation::tanh("hidden_activation", "hidden_preactivation",
                          HIDDEN_SPACE, 1));

  f.addOp(Operation::weightsMatrix("output_Wy", HIDDEN_SPACE, INPUT_SPACE));

  f.addOp(Operation::matrixProduct("Wy_h", "output_Wy", "hidden_activation",
                                   HIDDEN_SPACE1, INPUT_SPACE, 1));

  f.addOp(Operation::softmax("y", "Wy_h", INPUT_SPACE));
}
