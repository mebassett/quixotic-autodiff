// daft_tanh.h
#ifndef DAFT_TANH_H
#define DAFT_TANH_H

#include "daft_autodiff.h"

namespace DA {

void Tanh_computeGrad(Function* f, float* seed, Operation& op);
void Tanh_compute(Function* f, Operation& op);

} // namespace DA

#endif /* DAFT_TANH_H */
