#include <stdio.h>
#include "NN/randomNN.h"
#include "NN/layers/linear.h"

void buildRandomMLP(Network *nn, int numLayers, int sizes[]){
    nn->numLayers = 0;
    
    for (int i = 0; i<numLayers; i++){
        int in  = sizes[i];
        int out = sizes[i + 1];
        printf("Making a layer - In: %i, out: %i\n", in, out);

        LinearLayer *ll = malloc(sizeof(LinearLayer));
        int *wBuf = malloc(in * out * sizeof(sizeof(int)));
        int *bBuf = malloc(out * sizeof(sizeof(int)));
        int *yBuf = malloc(out * sizeof(sizeof(int)));

        assert(ll && wBuf && bBuf && yBuf);

        Matrix w, b;
        matrixInitRandom(&w, out, in, wBuf);
        matrixInitRandom(&b, out, 1, bBuf);
        initLinearLayer(ll, &w, &b);

        matrixInit(&nn->outs[i], out, 1, yBuf);
        addLayer(nn, (BaseLayer *)ll);
    }

    printf("Sucessfully created %i linear layers.\n", numLayers);
}


void freeRandomMLP(Network *nn){
    for (int i = 0; i < nn->numLayers; i++){
        LinearLayer *ll = (LinearLayer *)nn->layers[i];   // safe: buildRandomMLP only creates FFLayers
        free(ll->w.data);
        free(ll->b.data);
        free(ll);
        free(nn->outs[i].data);
    }
    nn->numLayers = 0;
}