// linear.c


#include "NN/layers/linear.h"


void initLinearLayer(LinearLayer *ll, Matrix *w){
    ll->w = *w;

    ll->in = w->cols;
    ll->out = w->rows;

    ll->base.forward = linearForward;
    ll->base.destroy = linearDestroy;
}

void linearForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    LinearLayer *l = (LinearLayer *)layer;
    matrixMatrixMultiplyTranspose(x, &l->w, y);
}

void linearDestroy(BaseLayer * layer){
    LinearLayer *l = (LinearLayer *)layer;
    // free(l->w.data);
    free(l);
}