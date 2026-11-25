// linearBias.c


#include "NN/layers/linearBias.h"


void initLinearBiasLayer(LinearWithBiasLayer *ll, Matrix *w, Matrix *b){
    ll->w = *w;
    ll->b = *b;

    ll->in = w->cols;
    ll->out = w->rows;

    ll->base.forward = linearBiasForward;
}

void linearBiasForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    LinearWithBiasLayer *l = (LinearWithBiasLayer *)layer;
    matrixMatrixMultiplyTranspose(x, &l->w, y);
    matrixMatrixAddition(&l->b, y, y);
}