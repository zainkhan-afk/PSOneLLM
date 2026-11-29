// NN/layers/base.h

#ifndef BASELAYER_H
#define BASELAYER_H
#include "primitives/matrix.h"

typedef struct {
    int pos;        // current token position
    int seqLen;
    int prevToken;

    Matrix tokens;

    Matrix freqsCos; // [512 x 4]
    Matrix freqsSin; // [512 x 4]


    Matrix scores; // [512 x 1]
    // Matrix attnOut; // [512 x 64]

    Matrix ffBuffer1; // [512 x 172]
    Matrix ffBuffer2; // [512 x 172]

    Matrix transformerBuffer; // [512 x 64]
    Matrix xq; // [1 x 64]

    Matrix output; // [1 x 512]
    Matrix layerOutputBuffer; // [512 x 64]

    // Matrix transformerBuffer2; // [512 x 64]
    // add more shared per-step data here as layers need it
} ForwardCtx;


typedef struct BaseLayer BaseLayer;

struct BaseLayer
{
    void (*forward)(BaseLayer *self, Matrix *x, Matrix *y, ForwardCtx *ctx);
    void (*destroy)(BaseLayer *self);
};


#endif