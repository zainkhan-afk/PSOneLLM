// NN/layers/RMSNorm.h

#ifndef RMS_NORM_H
#define RMS_NORM_H

#include "NN/layers/base.h"
#include "primitives/matrix.h"


typedef struct {
    BaseLayer base;

    int dim;
    int eps;

    Matrix w; // dim x 1

} RMSNormLayer;

void initRMSNormLayer(RMSNormLayer *el, int dim, int eps, Matrix *w);
void RMSNormForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void RMSNormDestroy(BaseLayer * layer);

#endif //RMS_NORM_H