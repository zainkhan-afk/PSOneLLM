#include "NN/layers/embedding.h"


void initEmbeddingLayer(EmbeddingLayer *el, Matrix *w){
    el->emb = *w;

    el->base.forward = embeddingForward;
    el->base.destroy = embeddingDestroy;
}

void embeddingForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    /*
    Embedding size : 512 x 64
    x size: SeqLen x 1
    y size: SeqLen x 64
    */
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    assert(y->cols == el->emb.cols);
    assert(x->rows >= ctx->seqLen && y->rows >= ctx->seqLen);
    
    for (int yR = 0; yR < ctx->seqLen; yR++){
        int tokId = getMatrixValueAt(x, yR, 0);
        assert(tokId >= 0 && tokId < el->emb.rows);
        for (int yC = 0; yC < el->emb.cols; yC++){
            int v = getMatrixValueAt(&el->emb, tokId, yC);
            setMatrixValueAt(y, yR, yC, v);
        }
    }
}


void embeddingDecode(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    matrixMatrixMultiplyTranspose(x, &el->emb, y);
}

void embeddingDestroy(BaseLayer * layer){
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    // free(el->emb.data);
    free(el);
}