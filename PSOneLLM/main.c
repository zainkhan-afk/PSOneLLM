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

    int *xBuf = malloc(MAX_SEQ_LEN * sizeof(int));

    matrixInit(&x, MAX_SEQ_LEN, 1, xBuf);
    setMatrixValueAt(&x, 0, 0, 0);
    buildForwardContext(&forwardCtx);
    forwardCtx.seqLen = 1;

    printf("\n");

    forwardCtx.prevToken = 0;
    while (1)
    {
        if (forwardCtx.seqLen < MAX_SEQ_LEN){
            forwardShallowTransformer(&st, &x, &forwardCtx);
            int nextToken = greedySelection(&forwardCtx);
            setMatrixValueAt(&x, forwardCtx.seqLen, 0, nextToken);
            // forwardCtx.prevToken = nextToken;
            forwardCtx.seqLen += 1;
        }

        char generatedText[MAX_SEQ_LEN];
        generatedText[0] = '>';
        for (int i = 1; i<forwardCtx.seqLen; i++){
            int prevTok = getMatrixValueAt(&x, i-1, 0);
            int currTok = getMatrixValueAt(&x, i, 0);
            char selectedChar = tokenToText(prevTok, currTok);
            generatedText[i] = selectedChar;
            printf("%c", selectedChar);
        }
        printf("\n");

        FntPrint(renderer.font_stream, generatedText);
        FntFlush(renderer.font_stream);
        displayGraphics(&renderer);
    }
    
    freeShallowTransformer(&st);
    return 0;
}