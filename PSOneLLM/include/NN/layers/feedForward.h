// NN/layers/feedForward.h

#ifndef FEED_FORWARD_H
#define FEED_FORWARD_H

#include "NN/layers/base.h"
#include "NN/layers/linear.h"

typedef struct{
    BaseLayer base;

    LinearLayer *w1;
    LinearLayer *w2;
    LinearLayer *w3;

} FeedForwardLayer;

void initFeedForward(FeedForwardLayer *ff, LinearLayer *w1, LinearLayer *w2, LinearLayer *w3);
void FeedForwardForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void FeedForwardDestroy(BaseLayer *layer);

#endif // FEED_FORWARD_H