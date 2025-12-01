#include <iostream>
#include <cstdlib>
#include "../src/adder.h"

int main() {
    int errors = 0;
    
    // Test case 1: Positive numbers
    int a1 = 10, b1 = 20, sum1;
    adder(a1, b1, sum1);
    int expected1 = 30;
    if (sum1 != expected1) {
        std::cout << "FAIL: Test 1 - Expected " << expected1 << ", got " << sum1 << std::endl;
        errors++;
    } else {
        std::cout << "PASS: Test 1 - " << a1 << " + " << b1 << " = " << sum1 << std::endl;
    }
    
    // Test case 2: Negative numbers
    int a2 = -15, b2 = 25, sum2;
    adder(a2, b2, sum2);
    int expected2 = 10;
    if (sum2 != expected2) {
        std::cout << "FAIL: Test 2 - Expected " << expected2 << ", got " << sum2 << std::endl;
        errors++;
    } else {
        std::cout << "PASS: Test 2 - " << a2 << " + " << b2 << " = " << sum2 << std::endl;
    }
    
    // Test case 3: Zero
    int a3 = 0, b3 = 100, sum3;
    adder(a3, b3, sum3);
    int expected3 = 100;
    if (sum3 != expected3) {
        std::cout << "FAIL: Test 3 - Expected " << expected3 << ", got " << sum3 << std::endl;
        errors++;
    } else {
        std::cout << "PASS: Test 3 - " << a3 << " + " << b3 << " = " << sum3 << std::endl;
    }
    
    // Test case 4: Both negative
    int a4 = -50, b4 = -30, sum4;
    adder(a4, b4, sum4);
    int expected4 = -80;
    if (sum4 != expected4) {
        std::cout << "FAIL: Test 4 - Expected " << expected4 << ", got " << sum4 << std::endl;
        errors++;
    } else {
        std::cout << "PASS: Test 4 - " << a4 << " + " << b4 << " = " << sum4 << std::endl;
    }
    
    // Summary
    std::cout << "\n==========================================\n";
    if (errors == 0) {
        std::cout << "All tests passed!" << std::endl;
        std::cout << "==========================================\n";
        return 0;
    } else {
        std::cout << "Tests failed: " << errors << std::endl;
        std::cout << "==========================================\n";
        return 1;
    }
}
