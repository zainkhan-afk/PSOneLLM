// primitives/mathFunctions.c


#include "primitives/mathFunctions.h"


// e^x for x <= 0, input and output in 20.12 fixed point.
int fixedExp(int x){
    if (x >= 0) return 4096;                              // e^0 = 1.0
    int t = (int)(((long long)-x * 94548) >> 16);         // -x * log2(e); 94548 = log2(e) * 65536
    int n = t >> 12;                                      // whole part
    if (n >= 13) return 0;                                // result below 1/4096: not representable
    int f = t & 4095;                                     // fractional part, 0..4095
    int k = f >> 7;                                       // table index, 0..31
    int r = f & 127;                                      // position between entries k and k+1
    int a = exp2NegTable[k], b = exp2NegTable[k + 1];
    int frac = a - (((a - b) * r) >> 7);                  // 2^(-f), interpolated
    return frac >> n;                                     // times 2^(-n)
}