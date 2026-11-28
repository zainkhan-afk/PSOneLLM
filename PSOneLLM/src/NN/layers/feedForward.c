// NN/layers/feedForward.c

#include "NN/layers/feedForward.h"
#include "primitives/activations.h"

void initFeedForward(FeedForwardLayer *ff, LinearLayer *w1, LinearLayer *w2, LinearLayer *w3){
    ff->w1 = w1;
    ff->w2 = w2;
    ff->w3 = w3;

    ff->base.forward = FeedForwardForward;
    ff->base.destroy = FeedForwardDestroy;
}

void FeedForwardForward(BaseLayer *layer, Matrix *x, Matrix *y, ForwardCtx *ctx){
    FeedForwardLayer *ff = (FeedForwardLayer *) layer;
    
    ff->w1->base.forward(&ff->w1->base, x, &ctx->ffBuffer1, ctx);

    SiLU(&ctx->ffBuffer1, &ctx->ffBuffer1);

    ff->w3->base.forward(&ff->w3->base, x,&ctx->ffBuffer2, ctx);

    // matrixMatrixAddition(&ctx->ffBuffer1, &ctx->ffBuffer2, &ctx->ffBuffer1);
    matrixMatrixElementWiseMultiply(&ctx->ffBuffer1, &ctx->ffBuffer2, &ctx->ffBuffer1);

    ff->w2->base.forward(&ff->w2->base, &ctx->ffBuffer1, y, ctx);
}

void FeedForwardDestroy(BaseLayer *layer){
    FeedForwardLayer *ff = (FeedForwardLayer *) layer;

    ff->w1->base.destroy(&ff->w1->base);
    ff->w2->base.destroy(&ff->w2->base);
    ff->w3->base.destroy(&ff->w3->base);

    free(ff);
}