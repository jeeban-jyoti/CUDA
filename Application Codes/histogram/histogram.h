#include <stdio.h>
#include <iostream>

#include <helper_functions.h>

void init_array(int *array, int array_size, int nbins) {
    for (size_t i = 0; i < array_size; i++) {
        array[i] = rand() % nbins;
    }
}

void histogram_cpu(const int *input, int size, int nbins, int *bins) {
    for (size_t i = 0; i < nbins; i++) {
        bins[i] = 0;
    }
    for (size_t i = 0; i < size; i++) {
        bins[input[i]]++;
    }
}

void cmp_results(int *input1, int *input2, int nbins) {
    int errors = 0;
    for (size_t i = 0; i < nbins; i++) {
        if (input1[i] != input2[i]) {
            errors++;
        }
    }
    if (errors == 0)
        printf("Histograms are the same\n");
    else
        printf("Histograms are not the same! Errors: %d\n", errors);
}

void print_histo(int *input, int size) {
    for (size_t i = 0; i < size; i++) {
        printf("%d ", input[i]);
        if (i + 1 % 10 == 0) printf("\n");
    }
}