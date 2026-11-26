// NN/layers/attention.c

#include "NN/layers/attention.h"

void initAttention(AttentionLayer *al, int dim, int nHeads, int nKVHeads, int nRep, int headDim
, LinearLayer *wq, LinearLayer *wk, LinearLayer *wv, LinearLayer *wo){
    al->dim = dim;
    al->nHeads = nHeads;
    al->nKVHeads = nKVHeads;
    al->nRep = nRep;
    al->headDim = headDim;

    al->wq = wq;
    al->wk = wk;
    al->wv = wv;
    al->wo = wo;


    al->base.forward = attentionForward;
    al->base.destroy = attentionDestroy;
}
void attentionForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    AttentionLayer *al = (AttentionLayer *)layer;

    matrixMatrixMultiplyTranspose(x, al->wq, &al->xq); // [T x 64]
    matrixMatrixMultiplyTranspose(x, al->wk, &al->xk); // [T x 32]
    matrixMatrixMultiplyTranspose(x, al->wv, &al->xv); // [T x 32]

    // Apply Rotary Embeddings here
    applyRoPE(al->wq, ctx, al->headDim);
    applyRoPE(al->wk, ctx, al->headDim);

    // Attention calculation
    for (int h = 0; h < al->nHeads; h++){
        int g = h / al->nRep;
        int qc = h * al->headDim;
        int kc = g * al->headDim;
        
        for (int r = 0; r < ctx->seqLen; r++){
            // Calculating Scors
            int maxVal = -2147483647;
            for (int c = 0; c <= r; c++){
                long long dotProd = 0;
                for (int d = 0; d < al->headDim; d++){    
                    dotProd += (long long) getMatrixValueAt(&al->xq, r, qc + d) * getMatrixValueAt(&al->xk, c, kc + d);
                }
                int s = (int) (dotProd * INV_SQRT8 >> (2*4096));
                setMatrixValueAt(&al->scores, r, c, s);
                if (s > maxVal) maxVal = s;
            }

            // Softmax Calulation
            long long sum = 0;
            
        }
    }
}

void attentionDestroy(BaseLayer *layer){
    AttentionLayer *a = (AttentionLayer *)layer;
    a->wq->base.destroy(a->wq);
    a->wk->base.destroy(a->wk);
    a->wv->base.destroy(a->wv);
    a->wo->base.destroy(a->wo);
    // free scratch buffers / KV cache
    free(a);
}


void applyRoPE(Matrix *x, ForwardCtx *ctx, int headDim){
   for (int r = 0; r<ctx->seqLen; r++){
    for (int c = 0; c<x->cols-1; c+=2){
        int i = (c % headDim) / 2;
        int cTheta = getMatrixValueAt(&ctx->freqsCos, r, i);
        int sTheta = getMatrixValueAt(&ctx->freqsSin, r, i);
        
        int v1 = getMatrixValueAt(x, r, c);
        int v2 = getMatrixValueAt(x, r, c+1);

        setMatrixValueAt(x, r, c,   (int)(((long long)v1*cTheta - (long long)v2*sTheta) >> 12));
        setMatrixValueAt(x, r, c+1, (int)(((long long)v1*sTheta + (long long)v2*cTheta) >> 12));
    }
   }
}
