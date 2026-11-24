// linear.c


#include "NN/layers/linear.h"


void initFFLayer(LinearLayer *ll, Matrix *w, Matrix *b){
    ll->w = *w;
    ll->b = *b;

    ll->in = w->cols;
    ll->out = w->rows;

    ll->base.forward = linearForward;
}

void linearForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    LinearLayer *l = (LinearLayer *)layer;
    matrixMatrixMultiply(&l->w, x, y);
    matrixMatrixAddition(&l->b, y, y);
}