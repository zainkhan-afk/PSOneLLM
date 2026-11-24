// ff.h
#include "primitives/matrix.h"
#include "NN/layers/base.h"

#ifndef FF_H
#define FF_H

typedef struct{
    BaseLayer base;
    Matrix w;
    Matrix b;

    int in;
    int out;
} FFLayer;

void initFFLayer(FFLayer *ff, Matrix *w, Matrix *b);
void FFForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);

#endif