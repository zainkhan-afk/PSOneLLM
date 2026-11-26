// NN/layers/base.h

#ifndef BASELAYER_H
#define BASELAYER_H
#include "primitives/matrix.h"

typedef struct {
    int pos;        // current token position
    int seqLen;

    Matrix freqsCos; // [512 x 4]
    Matrix freqsSin; // [512 x 4]
    // add more shared per-step data here as layers need it
} ForwardCtx;


typedef struct BaseLayer BaseLayer;

struct BaseLayer
{
    void (*forward)(BaseLayer *self, const Matrix *x, Matrix *y, ForwardCtx *ctx);
    void (*destroy)(BaseLayer *self);
};


#endif