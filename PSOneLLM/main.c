#include "graphics/renderer.h"
#include "NN/randomNN.h"
#include "NN/network.h"

Renderer renderer;
Network nn;
ForwardCtx forwardCtx;

int layerSizes[4] = {5, 7, 4, 1};
int main(){
    // srand(100);
    initGraphics(&renderer); InitGeom();
    buildRandomMLP(&nn, 3, layerSizes);

    Matrix x;

    int *xBuf = malloc(5 * sizeof(int));

    matrixInitRandom(&x, 5, 1, xBuf);

    for (int i = 0; i < 5; i++){
        printf("%i, ", getMatrixValueAt(&x, i, 0));
    }
    printf("\n");

    while (1)
    {
        networkForward(&nn, &x, &forwardCtx);
        printf("Final Output %i\n", nn.outs[nn.numLayers - 1].data[0]);
        setMatrixValueAt(&x, 2, 0, -4096 + rand() % (4096 - (-4096) + 1));
        displayGraphics(&renderer);
    }
    
    freeRandomMLP(&nn);
    return 0;
}