#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

// Fixed base-q1 layout from packed.py. Single caller, no heap allocation.
namespace idm {
static float first[8192], second[4096], kernels[6440], biases[65];
static float threshold;
static float readFloat(const uint8_t *p) {
    float f;
    memcpy(&f, p, sizeof f);
    return f;
}
static const int channels[] = {1, 8, 8, 16, 16, 16, 1, 1};

static bool init(const uint8_t *p, size_t size) {
    const uint8_t header[] = {'I','D','M','1',8,8,16,16,16};
    if (size != 6977 || memcmp(p, header, sizeof header)) return false;
    threshold = readFloat(p+9);
    p += 13;
    float *w = kernels, *b = biases;
    for (int layer=0; layer<7; ++layer) {
        int out = channels[layer+1], in = layer<5 ? channels[layer]*9 : 16;
        const uint8_t *scale = p;
        p += out*4;
        if (layer != 5) {
            memcpy(b, p, out*4);
            b += out;
            p += out*4;
        }
        for (int o=0; o<out; ++o) {
            float factor = readFloat(scale+4*o);
            for (int i=0; i<in; ++i) *w++ = (int8_t)*p++ * factor;
        }
    }
    return w == kernels + sizeof(kernels)/sizeof(float) && b == biases+65;
}

// Channel-first convolution with 1 pixel zero padding and a fused ReLU.
static void conv(const float *x, float *y, const float *w, const float *b,
                 int side, int in, int out, int stride) {
    int n = side/stride;
    for (int o=0; o<out; ++o) {
        for (int r=0; r<n; ++r) {
            for (int c=0; c<n; ++c) {
                int top = r*stride-1, left = c*stride-1;
                float sum = b[o];
                const float *k = w + o*in*9;
                for (int i=0; i<in; ++i, k+=9) {
                    const float *plane = x + i*side*side;
                    for (int j=0; j<3; ++j) {
                        if (unsigned(top+j) >= unsigned(side)) continue;
                        const float *row = plane + (top+j)*side + (left+1);
                        if (left>=0) sum += row[-1]*k[j*3];
                        sum += row[0]*k[j*3+1];
                        if (left+2<side) sum += row[1]*k[j*3+2];
                    }
                }
                *y++ = sum>0 ? sum : 0;
            }
        }
    }
}

static float predict(const uint8_t *gray) {
    for (int i=0; i<4096; ++i) second[i] = gray[i]/127.5f-1;
    int side=64;
    const float *w=kernels, *b=biases;
    for (int i=0; i<5; ++i) {
        int stride = i<3 ? 2 : 1;
        conv(i%2 ? first : second, i%2 ? second : first, w, b,
             side, channels[i], channels[i+1], stride);
        side /= stride;
        w += channels[i]*channels[i+1]*9;
        b += channels[i+1];
    }
    float scores[64], peak=-INFINITY;
    for (int j=0; j<64; ++j) {
        float score=0;
        for (int i=0; i<16; ++i) score += first[i*64+j]*w[i];
        scores[j]=score;
        if (score>peak) peak=score;
    }
    float norm=0, value=0;
    for (int j=0; j<64; ++j) {
        float a=expf(scores[j]-peak);
        norm += a;
        float logit=0;
        for (int i=0; i<16; ++i) logit += first[i*64+j]*w[16+i];
        value += a*logit;
    }
    return *b + value/norm;
}
}
