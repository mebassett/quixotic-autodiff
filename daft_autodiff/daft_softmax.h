// daft_softmax.h
#ifndef DAFT_SOFTMAX_H
#define DAFT_SOFTMAX_H

#include "daft_autodiff.h"

namespace DA {

void Softmax_computeGrad(Function* f, float* seed, Operation& op);
void Softmax_compute(Function* f, Operation& op);

} // namespace DA

#endif /* DAFT_SOFTMAX_H */
