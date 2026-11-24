#include "graphics/renderer.h"


Renderer renderer;

int main(){
    // srand(100);
    initGraphics(&renderer);

    while (1)
    {
        displayGraphics(&renderer);
    }
    
    return 0;
}