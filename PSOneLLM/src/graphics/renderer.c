#include "graphics/renderer.h"


void initGraphics(Renderer* renderer){
    // Reset GPU and enable interrupts
    ResetGraph(0);

    // Configures the pair of DISPENVs for 320x240 mode (NTSC)
    SetDefDispEnv(&renderer->disp[0], 0, 0, 320, 240);
    SetDefDispEnv(&renderer->disp[1], 320, 0, 320, 240);

    // Configures the pair of DRAWENVs for the DISPENVs
    SetDefDrawEnv(&renderer->draw[0], 320, 0, 320, 240);
    SetDefDrawEnv(&renderer->draw[1], 0, 0, 320, 240);
    
    // Specifies the clear color of the DRAWENV
    setRGB0(&renderer->draw[0], 63, 0, 127);
    setRGB0(&renderer->draw[1], 63, 0, 127);

    // Enable background clear
    renderer->draw[0].isbg = 1;
    renderer->draw[1].isbg = 1;

    // Apply environments
    PutDispEnv(&renderer->disp[0]);
    PutDrawEnv(&renderer->draw[0]);

    // Make sure db starts with zero
    renderer->db = 0;

    // Load the internal font texture
    FntLoad(960, 0);
    // Create the text stream
    renderer->font_stream = FntOpen(0, 8, 320, 224, 0, 100);
}

void displayGraphics(Renderer* renderer){
    // Wait for GPU to finish drawing and V-Blank
    DrawSync(0);
    VSync(0);

    // Flip buffer counter
    renderer->db = !renderer->db;

    // Apply environments
    PutDispEnv(&renderer->disp[renderer->db]);
    PutDrawEnv(&renderer->draw[renderer->db]);

    // Enable display
    SetDispMask(1);
}