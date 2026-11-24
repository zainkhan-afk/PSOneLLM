// linear.h
#include "primitives/matrix.h"
#include "NN/layers/base.h"

#ifndef LINEAR_H
#define LINEAR_H

typedef struct{
    BaseLayer base;
    Matrix w;
    Matrix b;

    int in;
    int out;
} LinearLayer;

void initLinearLayer(LinearLayer *ff, Matrix *w, Matrix *b);
void linearForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);

#endif