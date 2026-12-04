// NN/Stories260k.c

#include "NN/Stories260k.h"
#include "NN/config.h"
#include "primitives/tables.h"
#include "NN/weights.h"

void buildStories260k(Stories260k *st){
    st->nn.numLayers = 0;
    st->el = createEmbeddingLayer(VOCAB_SIZE, MAX_DIM, &tokEmbeddingWeights[0][0]);

    // Layer 0
    TransformerWeights tWeights0;

    tWeights0.attRMSNorm = &layer0AttentionNormWeights[0];
    tWeights0.attWQ = &layer0WqWeights[0][0];
    tWeights0.attWK = &layer0WkWeights[0][0];
    tWeights0.attWV = &layer0WvWeights[0][0];
    tWeights0.attWO = &layer0WoWeights[0][0];

    tWeights0.ffRMSNorm = &layer0FfnNormWeights[0];
    tWeights0.ffW1 = &layer0W1Weights[0][0];
    tWeights0.ffW2 = &layer0W2Weights[0][0];
    tWeights0.ffW3 = &layer0W3Weights[0][0];

    TransformerLayer *tl0 = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS, &tWeights0);
    addLayer(&st->nn, &tl0->base);

    // Layer 1
    TransformerWeights tWeights1;

    tWeights1.attRMSNorm = &layer1AttentionNormWeights[0];
    tWeights1.attWQ = &layer1WqWeights[0][0];
    tWeights1.attWK = &layer1WkWeights[0][0];
    tWeights1.attWV = &layer1WvWeights[0][0];
    tWeights1.attWO = &layer1WoWeights[0][0];

    tWeights1.ffRMSNorm = &layer1FfnNormWeights[0];
    tWeights1.ffW1 = &layer1W1Weights[0][0];
    tWeights1.ffW2 = &layer1W2Weights[0][0];
    tWeights1.ffW3 = &layer1W3Weights[0][0];

    TransformerLayer *tl1 = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS, &tWeights1);
    addLayer(&st->nn, &tl1->base);

    // Layer 2
    TransformerWeights tWeights2;

    tWeights2.attRMSNorm = &layer2AttentionNormWeights[0];
    tWeights2.attWQ = &layer2WqWeights[0][0];
    tWeights2.attWK = &layer2WkWeights[0][0];
    tWeights2.attWV = &layer2WvWeights[0][0];
    tWeights2.attWO = &layer2WoWeights[0][0];

    tWeights2.ffRMSNorm = &layer2FfnNormWeights[0];
    tWeights2.ffW1 = &layer2W1Weights[0][0];
    tWeights2.ffW2 = &layer2W2Weights[0][0];
    tWeights2.ffW3 = &layer2W3Weights[0][0];

    TransformerLayer *tl2 = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS, &tWeights2);
    addLayer(&st->nn, &tl2->base);

    // Layer 3
    TransformerWeights tWeights3;

    tWeights3.attRMSNorm = &layer3AttentionNormWeights[0];
    tWeights3.attWQ = &layer3WqWeights[0][0];
    tWeights3.attWK = &layer3WkWeights[0][0];
    tWeights3.attWV = &layer3WvWeights[0][0];
    tWeights3.attWO = &layer3WoWeights[0][0];

    tWeights3.ffRMSNorm = &layer3FfnNormWeights[0];
    tWeights3.ffW1 = &layer3W1Weights[0][0];
    tWeights3.ffW2 = &layer3W2Weights[0][0];
    tWeights3.ffW3 = &layer3W3Weights[0][0];

    TransformerLayer *tl3 = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS, &tWeights3);
    addLayer(&st->nn, &tl3->base);

    // Layer 4
    TransformerWeights tWeights4;

    tWeights4.attRMSNorm = &layer4AttentionNormWeights[0];
    tWeights4.attWQ = &layer4WqWeights[0][0];
    tWeights4.attWK = &layer4WkWeights[0][0];
    tWeights4.attWV = &layer4WvWeights[0][0];
    tWeights4.attWO = &layer4WoWeights[0][0];

    tWeights4.ffRMSNorm = &layer4FfnNormWeights[0];
    tWeights4.ffW1 = &layer4W1Weights[0][0];
    tWeights4.ffW2 = &layer4W2Weights[0][0];
    tWeights4.ffW3 = &layer4W3Weights[0][0];

    TransformerLayer *tl4 = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS, &tWeights4);
    addLayer(&st->nn, &tl4->base);

    // Final norm
    RMSNormLayer *rmsL = createRMSNormLayer(MAX_DIM, NORM_EPS, &finalNormWeights[0]);
    addLayer(&st->nn, &rmsL->base);
}

void forwardStories260k(Stories260k *st, int tokID, ForwardCtx *ctx){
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

void freeStories260k(Stories260k *st){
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