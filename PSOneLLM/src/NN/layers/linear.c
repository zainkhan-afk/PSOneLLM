// linear.c


#include "NN/layers/linear.h"


void initLinearLayer(LinearLayer *ll, Matrix *w){
    ll->w = *w;

    ll->in = w->cols;
    ll->out = w->rows;

    ll->base.forward = linearForward;
}

void linearForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    LinearLayer *l = (LinearLayer *)layer;
    matrixMatrixMultiply(&l->w, x, y);
}