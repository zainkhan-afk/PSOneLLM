#include "graphics/renderer.h"
#include "NN/Stories260k.h"
#include "NN/network.h"
#include "NN/config.h"
#include "primitives/tables.h"

Renderer renderer;
Stories260k model;
ForwardCtx forwardCtx;

int layerSizes[4] = {5, 7, 4, 1};
int main(){
    // srand(100);
    initGraphics(&renderer); InitGeom();
    buildStories260k(&model);

    buildForwardContext(&forwardCtx);
    forwardCtx.seqLen = 1;

    printf("\n");
    setMatrixValueAt(&forwardCtx.tokens, 0, 0, 0);


    int currentToken = getMatrixValueAt(&forwardCtx.tokens, 0, 0);
    while (1)
    {
        if (forwardCtx.seqLen < MAX_SEQ_LEN){
            forwardStories260k(&model, currentToken, &forwardCtx);
            currentToken = greedySelection(&forwardCtx);
            // printf("%i | %s\n", forwardCtx.pos, tokenToText(getMatrixValueAt(&forwardCtx.tokens, forwardCtx.seqLen - 1, 0), currentToken));
            setMatrixValueAt(&forwardCtx.tokens, forwardCtx.seqLen, 0, currentToken);
            forwardCtx.prevToken = currentToken;
            forwardCtx.seqLen += 1;
            forwardCtx.pos += 1;
        }

        for (int i = 1; i<forwardCtx.seqLen; i++){
            int prevTok = getMatrixValueAt(&forwardCtx.tokens, i-1, 0);
            int currTok = getMatrixValueAt(&forwardCtx.tokens, i, 0);
            const char *piece = tokenToText(prevTok, currTok);
            FntPrint(renderer.font_stream, "%s", piece);
        }

        FntFlush(renderer.font_stream);
        displayGraphics(&renderer);
    }
    
    freeStories260k(&model);
    return 0;
}