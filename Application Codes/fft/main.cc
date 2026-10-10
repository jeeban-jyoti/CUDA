#include <helper_functions.h>
#include "helper.h"

#define DEBUG false

int main(int argc, char *argv[]) {
    int FFT_size = 1 << 4;
    int ClusterSize = 1;

    if (checkCmdLineFlag(argc, (const char **)argv, "ClusterSize"))
        ClusterSize =
            getCmdLineArgumentInt(argc, (const char **)argv, "ClusterSize");

    if (checkCmdLineFlag(argc, (const char **)argv, "FFT_size"))
        FFT_size = getCmdLineArgumentInt(argc, (const char **)argv, "FFT_size");

    if (DEBUG)
        printf("FFT Size: %d \t ClusterSize: %d\n", FFT_size, ClusterSize);

    bool inverse = false;

    float2 *h_input;
    float2 *h_output_gpuFFT;
    float2 *h_output_cpuFFT;

    if (DEBUG) printf("Host memory allocation...\t");
    h_input = (float2 *)malloc(FFT_size * sizeof(float2));
    h_output_gpuFFT = (float2 *)malloc(FFT_size * sizeof(float2));
    h_output_cpuFFT = (float2 *)malloc(FFT_size * sizeof(float2));
    if (DEBUG) printf("done.\n");

    if (DEBUG) printf("Host memory memset...\t\t");
    memset(h_input, 0.0, FFT_size * sizeof(float2));
    memset(h_output_gpuFFT, 0.0, FFT_size * sizeof(float2));
    memset(h_output_cpuFFT, 0.0, FFT_size * sizeof(float2));
    if (DEBUG) printf("done.\n");

    if (DEBUG) printf("Initializing data with random numbers...\t");
    srand(time(NULL));
    for (int f = 0; f < FFT_size; f++) {
        h_input[f].y = rand() / (float)RAND_MAX;
        h_input[f].x = rand() / (float)RAND_MAX;
    }
    if (DEBUG) printf("done.\n");

    fft_cpu(h_input, h_output_cpuFFT, FFT_size, inverse);

    gpu_fft(h_input, h_output_gpuFFT, FFT_size, ClusterSize);

    double cumulative_error, mean_error;
    int nErrors = 0;
    nErrors = Compare_data(h_output_cpuFFT, h_output_gpuFFT, FFT_size, 1,
                           &cumulative_error, &mean_error);
    if (nErrors == 0)
        printf("  FFT test:\033[1;32mPASSED\033[0m\n");
    else {
        printf("  FFT test:\033[1;31mFAILED\033[0m\n");
        printf("Number of Errors: %d / %d\n", nErrors, FFT_size);
        exit(EXIT_FAILURE);
    }

    free(h_input);
    free(h_output_gpuFFT);
    free(h_output_cpuFFT);

    return (0);
}
