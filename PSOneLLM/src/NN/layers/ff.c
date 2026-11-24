// ff.c


#include "NN/layers/ff.h"


void initFFLayer(FFLayer *ff, Matrix *w, Matrix *b){
    ff->w = *w;
    ff->b = *b;

    ff->in = w->cols;
    ff->out = w->rows;

    ff->base.forward = FFForward;
}

void FFForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    FFLayer *l = (FFLayer *)layer;
    matrixMatrixMultiply(&l->w, x, y);
    matrixMatrixAddition(&l->b, y, y);
}