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

void initFFLayer(FFLayer *ff, int in, int out);
void FFForward();


#endif