// graphics/renderer.h

#ifndef RENDERER_H
#define RENDERER_H

#include <psxgpu.h>
#include <psxgte.h>


typedef struct
{
    DISPENV disp[2];
    DRAWENV draw[2];

    int db;
    int font_stream;
} Renderer;


void initGraphics(Renderer* renderer);
void displayGraphics(Renderer* renderer);

#endif //RENDERER_H