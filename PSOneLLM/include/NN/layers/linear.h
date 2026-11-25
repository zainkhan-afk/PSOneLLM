// linear.h
#include "primitives/matrix.h"
#include "NN/layers/base.h"

#ifndef LINEAR_H
#define LINEAR_H

typedef struct{
    BaseLayer base;
    Matrix w;

    int in;
    int out;
} LinearLayer;

void initLinearLayer(LinearLayer *ff, Matrix *w);
void linearForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void linearDestroy(BaseLayer * layer);

#endif