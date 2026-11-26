// NN/layers/transformer.c

#include "NN/layers/transformer.h"



void initTransformer(TransformerLayer *tl, AttentionLayer *at, RMSNormLayer *atNorm, FeedForwardLayer *ff, RMSNormLayer *ffNorm){
    tl->at = at;
    tl->atNorm = atNorm;
    tl->ff = ff;
    tl->ffNorm = ffNorm;

    tl->base.forward = transformerForward;
    tl->base.destroy = transformerDestroy;
}

void transformerForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    TransformerLayer *tl = (TransformerLayer *) layer;

    tl->atNorm->base.forward(tl->atNorm, x, &ctx->transformerBuffer, ctx);
    tl->at->base.forward(tl->at, &ctx->transformerBuffer, &ctx->transformerBuffer, ctx);
    matrixMatrixAddition(x, &ctx->transformerBuffer, x);


    tl->ffNorm->base.forward(tl->ffNorm, x, &ctx->transformerBuffer, ctx);
    tl->ff->base.forward(tl->ff, &ctx->transformerBuffer, &ctx->transformerBuffer, ctx);
    matrixMatrixAddition(x, &ctx->transformerBuffer, x);
}

void transformerDestroy(BaseLayer *layer){

}