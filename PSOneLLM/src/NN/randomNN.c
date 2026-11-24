#include <stdio.h>
#include "NN/randomNN.h"
#include "NN/layers/ff.h"

void buildRandomMLP(Network *nn, int numLayers, int sizes[]){
    nn->numLayers = 0;
    
    for (int i = 0; i<numLayers; i++){
        int in  = sizes[i];
        int out = sizes[i + 1];
        printf("Making a layer - In: %i, out: %i\n", in, out);

        FFLayer *ff = malloc(sizeof(FFLayer));
        int *wBuf = malloc(in * out * sizeof(sizeof(int)));
        int *bBuf = malloc(out * sizeof(sizeof(int)));
        int *yBuf = malloc(out * sizeof(sizeof(int)));

        assert(ff && wBuf && bBuf && yBuf);

        Matrix w, b;
        matrixInitRandom(&w, out, in, wBuf);
        matrixInitRandom(&b, out, 1, bBuf);
        initFFLayer(ff, &w, &b);

        matrixInit(&nn->outs[i], out, 1, yBuf);
        addLayer(nn, (BaseLayer *)ff);
    }

    printf("Sucessfully created %i ff layers.\n", numLayers);
}


void freeRandomMLP(Network *nn){
    for (int i = 0; i < nn->numLayers; i++){
        FFLayer *ff = (FFLayer *)nn->layers[i];   // safe: buildRandomMLP only creates FFLayers
        free(ff->w.data);
        free(ff->b.data);
        free(ff);
        free(nn->outs[i].data);
    }
    nn->numLayers = 0;
}