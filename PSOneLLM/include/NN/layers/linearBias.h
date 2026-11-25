// linearBias.h
#include "primitives/matrix.h"
#include "NN/layers/base.h"

#ifndef LINEAR_BIAS_H
#define LINEAR_BIAS_H

typedef struct{
    BaseLayer base;
    Matrix w;
    Matrix b;

    int in;
    int out;
} LinearWithBiasLayer;

void initLinearBiasLayer(LinearWithBiasLayer *ff, Matrix *w, Matrix *b);
void linearBiasForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);

#endif