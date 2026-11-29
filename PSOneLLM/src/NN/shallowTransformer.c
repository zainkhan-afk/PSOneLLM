// NN/shallowTransformer.c

#include "NN/shallowTransformer.h"
#include "NN/config.h"
#include "primitives/tables.h"
#include "NN/weights.h"

void buildShallowTransformer(ShallowTransformer *st){
    st->nn.numLayers = 0;
    st->el = createEmbeddingLayer(VOCAB_SIZE, MAX_DIM, &tokEmbeddingWeights[0][0]);
    
    TransformerWeights tWeights;
    
    tWeights.attRMSNorm = &layer0AttentionNormWeights[0];
    tWeights.attWQ = &layer0WqWeights[0][0];
    tWeights.attWK = &layer0WkWeights[0][0];
    tWeights.attWV = &layer0WvWeights[0][0];
    tWeights.attWO = &layer0WoWeights[0][0];


    tWeights.ffRMSNorm = &layer0FfnNormWeights[0];
    tWeights.ffW1 = &layer0W1Weights[0][0];
    tWeights.ffW2 = &layer0W2Weights[0][0];
    tWeights.ffW3 = &layer0W3Weights[0][0];
    
    TransformerLayer *tl = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS, &tWeights);
    RMSNormLayer *rmsL = createRMSNormLayer(MAX_DIM, NORM_EPS, &finalNormWeights[0]);
    addLayer(&st->nn, &tl->base);
    addLayer(&st->nn, &rmsL->base);
}

void forwardShallowTransformer(ShallowTransformer *st, int tokID, ForwardCtx *ctx){
    assert(ctx->pos >= 0 && ctx->pos < MAX_SEQ_LEN);
    
    // ctx->layerOutputBuffer.rows = ctx->seqLen;
    // ctx->transformerBuffer.rows = ctx->seqLen;
    // ctx->ffBuffer1.rows         = ctx->seqLen;
    // ctx->ffBuffer2.rows         = ctx->seqLen;

    embeddingForward(&st->el->base, tokID, &ctx->layerOutputBuffer, ctx);
    networkForward(&st->nn, &ctx->layerOutputBuffer, ctx);
    
    // Matrix xLast;
    // matrixInit(&xLast, 1, ctx->layerOutputBuffer.cols, &ctx->layerOutputBuffer.data[(ctx->seqLen - 1) * ctx->layerOutputBuffer.cols]);
    embeddingDecode(&st->el->base, &ctx->layerOutputBuffer, &ctx->output, ctx);
}

void freeShallowTransformer(ShallowTransformer *st){
}


void buildForwardContext(ForwardCtx *ctx){
    matrixInit(&ctx->freqsCos, MAX_SEQ_LEN, HEAD_DIM / 2, &freqsCosTable[0][0]);
    matrixInit(&ctx->freqsSin, MAX_SEQ_LEN, HEAD_DIM / 2, &freqsSinTable[0][0]);

    int *tokensBuf = malloc(MAX_SEQ_LEN * sizeof(int));
    matrixInit(&ctx->tokens, MAX_SEQ_LEN, 1, tokensBuf);
    
    int *scoresBuff = malloc(MAX_SEQ_LEN * sizeof(int));
    matrixInit(&ctx->scores, MAX_SEQ_LEN, 1, scoresBuff);

    int *ffBuffer1Data  = malloc(FF_HIDDEN_SIZE * sizeof(int));
    int *ffBuffer2Data  = malloc(FF_HIDDEN_SIZE * sizeof(int));
    matrixInit(&ctx->ffBuffer1, 1, FF_HIDDEN_SIZE, ffBuffer1Data);
    matrixInit(&ctx->ffBuffer2, 1, FF_HIDDEN_SIZE, ffBuffer2Data);


    int *transformerBufferData = malloc(MAX_DIM * sizeof(int));
    matrixInit(&ctx->transformerBuffer, 1, MAX_DIM, transformerBufferData);
    int *qBuff = malloc(MAX_DIM * sizeof(int));
    matrixInit(&ctx->xq, 1, MAX_DIM, qBuff);

    int *outputData = malloc(MAX_SEQ_LEN * sizeof(int));
    matrixInit(&ctx->output, 1, MAX_SEQ_LEN, outputData);

    int *layerOutputBufferData = malloc(MAX_DIM * sizeof(int));
    matrixInit(&ctx->layerOutputBuffer, 1, MAX_DIM, layerOutputBufferData);



    // Matrix scores; // [512 x 1]

    // Matrix ffBuffer1; // [512 x 172]
    // Matrix ffBuffer2; // [512 x 172]

    // Matrix transformerBuffer; // [512 x 64]

    // Matrix output; // [1 x 512]
    // Matrix layerOutputBuffer; // [512 x 64]
}