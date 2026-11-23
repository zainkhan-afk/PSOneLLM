// base.h
#ifndef BASELAYER_H
#define BASELAYER_H
typedef struct BaseLayer BaseLayer;

struct BaseLayer
{
    void (*forward)(BaseLayer *l);
};


#endif