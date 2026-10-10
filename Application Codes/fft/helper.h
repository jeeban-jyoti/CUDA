#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <iostream>

const double max_error = 1.0;

void Generate_signal(float *signal, int samples) {
    float f1, f2, a1, a2;
    f1 = 1.0 / 8.0;
    f2 = 2.0 / 8.0;
    a1 = 1.0;
    a2 = 0.5;

    for (int f = 0; f < samples; f++) {
        signal[f] =
            a1 * sin(2.0 * 3.141592654 * f1 * f) +
            a2 * sin(2.0 * 3.141592654 * f2 * f + (3.0 * 3.141592654) / 4.0);
    }
}

float get_error(float A, float B) {
    float error, div_error = 10000, per_error = 10000, order = 0;
    int power;
    if (A < 0) A = -A;
    if (B < 0) B = -B;

    if (A > B) {
        div_error = A - B;
        if (B > 10) {
            power = (int)log10(B);
            order = pow(10, power);
            div_error = div_error / order;
        }
    } else {
        div_error = B - A;
        if (A > 10) {
            power = (int)log10(A);
            order = pow(10, power);
            div_error = div_error / order;
        }
    }

    if (div_error < per_error)
        error = div_error;
    else
        error = per_error;
    return (error);
}

int Compare_data(float2 *cuFFT_result, float2 *smFFT_result, int FFT_size,
                 int nFFTs, double *cumulative_error, double *mean_error) {
    double error;
    int nErrors = 0;
    double dtemp;
    int cislo = 0;

    dtemp = 0;
    for (int i = 0; i < nFFTs; i++) {
        for (int f = 0; f < FFT_size; f++) {
            int pos = i * FFT_size + f;
            float error_real, error_img;
            error_real = get_error(cuFFT_result[pos].x, smFFT_result[pos].x);
            error_img = get_error(cuFFT_result[pos].y, smFFT_result[pos].y);
            if (error_real >= error_img)
                error = error_real;
            else
                error = error_img;
            if (error > max_error) {
                // printf("Error=%f; cpuFFT=[%f;%f] gpuFFT=[%f;%f] pos=%d\n",
                // error, cuFFT_result[pos].x, cuFFT_result[pos].y,
                // smFFT_result[pos].x, smFFT_result[pos].y, pos);
                cislo++;
                nErrors++;
            }
            dtemp += error;
        }
    }
    *cumulative_error = dtemp;
    *mean_error = dtemp / (double)(FFT_size * nFFTs);
    return (nErrors);
}

void fft_cpu(const float2 *input, float2 *output, int FFT_size, bool inverse) {
    int fft_direction = 0;
    if (inverse)
        fft_direction = FFTW_BACKWARD;
    else
        fft_direction = FFTW_FORWARD;

    fftwf_complex *in, *out;
    fftwf_plan p;

    in = (fftwf_complex *)fftwf_malloc(sizeof(fftw_complex) * FFT_size);
    out = (fftwf_complex *)fftwf_malloc(sizeof(fftw_complex) * FFT_size);

    for (int i = 0; i < FFT_size; i++) {
        in[i][0] = input[i].x;
        in[i][1] = input[i].y;
    }

    p = fftwf_plan_dft_1d(FFT_size, in, out, fft_direction, FFTW_ESTIMATE);

    fftwf_execute(p);

    for (int i = 0; i < FFT_size; i++) {
        output[i].x = out[i][0];
        output[i].y = out[i][1];
    }

    fftwf_destroy_plan(p);
    fftwf_free(in);
    fftwf_free(out);
}

void gpu_fft(float2 *input, float2 *output, int FFT_size, int cluster_size);