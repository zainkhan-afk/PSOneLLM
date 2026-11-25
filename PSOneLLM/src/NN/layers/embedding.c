#include "NN/layers/embedding.h"


void initEmbeddingLayer(EmbeddingLayer *el, Matrix *w){
    el->emb = *w;

    el->base.forward = embeddingForward;
    el->base.destroy = embeddingDestroy;
}

void embeddingForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    /*
    Embedding size : 512 x 64
    x size: 1 x SeqLen
    y size: 64 x SeqLen
    */
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    assert(y->rows == el->emb.cols);
    assert(x->cols >= ctx->seqLen && y->cols >= ctx->seqLen);
    
    for (int yC = 0; yC < ctx->seqLen; yC++){
        int tokId = getMatrixValueAt(x, 0, yC);
        assert(tokId >= 0 && tokId < el->emb.rows);
        for (int yR = 0; yR < el->emb.cols; yR++){
            int v = getMatrixValueAt(&el->emb, tokId, yR);
            setMatrixValueAt(y, yR, yC, v);
        }
    }
}

void embeddingDestroy(BaseLayer * layer){
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    free(el->emb.data);
    free(el);
}