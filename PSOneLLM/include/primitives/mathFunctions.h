// primitives/mathFunctions.h

#ifndef MATH_FUNCTIONS_H
#define MATH_FUNCTIONS_H

// 2^(-k/32) for k = 0..32, in 20.12 fixed point (4096 = 1.0)
static const int exp2NegTable[33] = {
    4096, 4008, 3922, 3838, 3756, 3676, 3597, 3520, 3444, 3371, 3298,
    3228, 3158, 3091, 3025, 2960, 2896, 2834, 2774, 2714, 2656, 2599,
    2543, 2489, 2435, 2383, 2332, 2282, 2233, 2186, 2139, 2093, 2048
};

int fixedExp(int x);

#endif // MATH_FUNCTIONS_H