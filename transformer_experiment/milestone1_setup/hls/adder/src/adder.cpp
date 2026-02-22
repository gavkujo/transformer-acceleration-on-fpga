#include "adder.h"

// Top function for HLS synthesis
// Simple adder to verify environment setup
void adder(int a, int b, int &sum) {
    #pragma HLS INTERFACE mode=s_axilite port=a
    #pragma HLS INTERFACE mode=s_axilite port=b
    #pragma HLS INTERFACE mode=s_axilite port=sum
    #pragma HLS INTERFACE mode=s_axilite port=return
    
    sum = a + b;
}
