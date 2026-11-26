// NN/layers/attention.h

#ifndef ATTENTION_H
#define ATTENTION_H

#include "NN/layers/base.h"
#include "NN/layers/linear.h"

#define INV_SQRT8 1448


typedef struct{
    BaseLayer base;

    int dim;
    int nHeads;
    int nKVHeads;
    int nRep;
    int headDim;

    Matrix xq; // [512 x 64]
    Matrix xk; // [512 x 32]
    Matrix xv; // [512 x 32]

    Matrix scores; // [512 x 512]

    LinearLayer *wq;
    LinearLayer *wk;
    LinearLayer *wv;
    LinearLayer *wo;

} AttentionLayer;

void initAttention(AttentionLayer *al, int dim, int nHeads, int nKVHeads, int nRep, int headDim,
    LinearLayer *wq, LinearLayer *wk, LinearLayer *wv, LinearLayer *wo
);
void attentionForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void attentionDestroy(BaseLayer *layer);

void applyRoPE(Matrix *xq, Matrix *xk, ForwardCtx *ctx);

#endif