#include "graphics/renderer.h"
#include "NN/shallowTransformer.h"
#include "NN/network.h"
#include "NN/config.h"
#include "primitives/tables.h"

Renderer renderer;
ShallowTransformer st;
ForwardCtx forwardCtx;

int layerSizes[4] = {5, 7, 4, 1};
int main(){
    // srand(100);
    initGraphics(&renderer); InitGeom();
    buildShallowTransformer(&st);

    Matrix x;

    int *xBuf = malloc(5 * sizeof(int));

    matrixInit(&x, 5, 1, xBuf);
    setMatrixValueAt(&x, 0, 0, 10);
    setMatrixValueAt(&x, 1, 0, 11);
    setMatrixValueAt(&x, 2, 0, 12);
    setMatrixValueAt(&x, 3, 0, 13);
    setMatrixValueAt(&x, 4, 0, 14);

    forwardCtx.seqLen = 5;
    matrixInit(&forwardCtx.freqsCos, MAX_SEQ_LEN, HEAD_DIM / 2, &freqsCosTable[0][0]);
    matrixInit(&forwardCtx.freqsSin, MAX_SEQ_LEN, HEAD_DIM / 2, &freqsSinTable[0][0]);


    for (int i = 0; i < 5; i++){
        printf("%i, ", getMatrixValueAt(&x, i, 0));
    }
    printf("\n");

    while (1)
    {
        forwardShallowTransformer(&st, &x, &forwardCtx);
        // networkForward(&nn, &x, &forwardCtx);
        // printf("Final Output %i\n", nn.outs[nn.numLayers - 1].data[0]);
        setMatrixValueAt(&x, 2, 0, -4096 + rand() % (4096 - (-4096) + 1));
        displayGraphics(&renderer);
    }
    
    freeShallowTransformer(&st);
    return 0;
}