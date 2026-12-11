#ifndef NR_SSB_AVX2_KERNELS_H
#define NR_SSB_AVX2_KERNELS_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__AVX2__) && defined(__FMA__)

static inline float nr_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

static inline float nr_dot_f32(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float sum = nr_hsum256_ps(acc);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void nr_token_axis_linear_f32(
    const float *X,
    const float *W,
    const float *b,
    float       *Y,
    int          in_t,
    int          out_t,
    int          d)
{
    for (int o = 0; o < out_t; ++o) {
        const float *w_row = W + (size_t)o * (size_t)in_t;
        float       *y_row = Y + (size_t)o * (size_t)d;
        const float  bias = (b != NULL) ? b[o] : 0.0f;
        const __m256 vbias = _mm256_set1_ps(bias);

        int c = 0;
        for (; c + 8 <= d; c += 8) {
            __m256 acc = vbias;
            for (int t = 0; t < in_t; ++t) {
                __m256 wt = _mm256_set1_ps(w_row[t]);
                __m256 xv = _mm256_loadu_ps(X + (size_t)t * (size_t)d + c);
                acc = _mm256_fmadd_ps(wt, xv, acc);
            }
            _mm256_storeu_ps(y_row + c, acc);
        }
        for (; c < d; ++c) {
            float acc = bias;
            for (int t = 0; t < in_t; ++t) {
                acc += w_row[t] * X[(size_t)t * (size_t)d + c];
            }
            y_row[c] = acc;
        }
    }
}

static inline void nr_layernorm_f32(
    const float *x,
    const float *gamma,
    const float *beta,
    float       *y,
    int          d,
    float        eps)
{
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= d; i += 8) {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    }
    float sum = nr_hsum256_ps(vsum);
    for (; i < d; ++i) {
        sum += x[i];
    }
    const float mu = sum / (float)d;
    const __m256 vmu = _mm256_set1_ps(mu);

    __m256 vvar = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmu);
        vvar = _mm256_fmadd_ps(dx, dx, vvar);
    }
    float var_sum = nr_hsum256_ps(vvar);
    for (; i < d; ++i) {
        float dx = x[i] - mu;
        var_sum += dx * dx;
    }
    const float inv_std = 1.0f / sqrtf(var_sum / (float)d + eps);
    const __m256 vinv = _mm256_set1_ps(inv_std);

    i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vg = _mm256_loadu_ps(gamma + i);
        __m256 vb = _mm256_loadu_ps(beta + i);
        __m256 norm = _mm256_mul_ps(_mm256_sub_ps(vx, vmu), vinv);
        __m256 out = _mm256_fmadd_ps(norm, vg, vb);
        _mm256_storeu_ps(y + i, out);
    }
    for (; i < d; ++i) {
        y[i] = ((x[i] - mu) * inv_std) * gamma[i] + beta[i];
    }
}

static inline void nr_vec_add_f32(
    const float *a,
    const float *b,
    float       *dst,
    int          n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(va, vb));
    }
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

static inline void nr_vec_add3_f32(
    const float *a,
    const float *b,
    const float *c,
    float       *dst,
    int          n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 vc = _mm256_loadu_ps(c + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_add_ps(va, vb), vc));
    }
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i] + c[i];
    }
}

static inline void nr_vec_mul_f32(
    const float *a,
    const float *b,
    float       *dst,
    int          n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(va, vb));
    }
    for (; i < n; ++i) {
        dst[i] = a[i] * b[i];
    }
}

static inline void nr_vec_mul_film_f32(
    const float *u,
    const float *se,
    const float *gamma,
    const float *beta,
    float       *dst,
    int          n)
{
    const __m256 vone = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vu = _mm256_loadu_ps(u + i);
        __m256 vse = _mm256_loadu_ps(se + i);
        __m256 vg = _mm256_loadu_ps(gamma + i);
        __m256 vb = _mm256_loadu_ps(beta + i);
        __m256 scale = _mm256_mul_ps(vse, _mm256_add_ps(vone, vg));
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vu, scale, vb));
    }
    for (; i < n; ++i) {
        dst[i] = u[i] * se[i] * (1.0f + gamma[i]) + beta[i];
    }
}

#else /* Pure ISO C99 scalar fallback */

static inline float nr_dot_f32(const float *a, const float *b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void nr_token_axis_linear_f32(
    const float *X,
    const float *W,
    const float *b,
    float       *Y,
    int          in_t,
    int          out_t,
    int          d)
{
    for (int o = 0; o < out_t; ++o) {
        const float *w_row = W + (size_t)o * (size_t)in_t;
        float       *y_row = Y + (size_t)o * (size_t)d;
        const float  bias = (b != NULL) ? b[o] : 0.0f;
        for (int c = 0; c < d; ++c) {
            y_row[c] = bias;
        }
        for (int t = 0; t < in_t; ++t) {
            const float  wt = w_row[t];
            const float *x_row = X + (size_t)t * (size_t)d;
            for (int c = 0; c < d; ++c) {
                y_row[c] += wt * x_row[c];
            }
        }
    }
}

static inline void nr_layernorm_f32(
    const float *x,
    const float *gamma,
    const float *beta,
    float       *y,
    int          d,
    float        eps)
{
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        sum += x[i];
    }
    const float mu = sum / (float)d;

    float var_sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        float dx = x[i] - mu;
        var_sum += dx * dx;
    }
    const float inv_std = 1.0f / sqrtf(var_sum / (float)d + eps);

    for (int i = 0; i < d; ++i) {
        y[i] = ((x[i] - mu) * inv_std) * gamma[i] + beta[i];
    }
}

static inline void nr_vec_add_f32(
    const float *a,
    const float *b,
    float       *dst,
    int          n)
{
    for (int i = 0; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

static inline void nr_vec_add3_f32(
    const float *a,
    const float *b,
    const float *c,
    float       *dst,
    int          n)
{
    for (int i = 0; i < n; ++i) {
        dst[i] = a[i] + b[i] + c[i];
    }
}

static inline void nr_vec_mul_f32(
    const float *a,
    const float *b,
    float       *dst,
    int          n)
{
    for (int i = 0; i < n; ++i) {
        dst[i] = a[i] * b[i];
    }
}

static inline void nr_vec_mul_film_f32(
    const float *u,
    const float *se,
    const float *gamma,
    const float *beta,
    float       *dst,
    int          n)
{
    for (int i = 0; i < n; ++i) {
        dst[i] = u[i] * se[i] * (1.0f + gamma[i]) + beta[i];
    }
}

#endif /* __AVX2__ && __FMA__ */

static inline void nr_linear_vec_f32(
    const float *x,
    const float *W,
    const float *b,
    float       *y,
    int          in_f,
    int          out_f)
{
    for (int o = 0; o < out_f; ++o) {
        const float bias = (b != NULL) ? b[o] : 0.0f;
        y[o] = bias + nr_dot_f32(x, W + (size_t)o * (size_t)in_f, in_f);
    }
}

static inline void nr_linear_batch_f32(
    const float *X,
    const float *W,
    const float *b,
    float       *Y,
    int          n_tokens,
    int          in_f,
    int          out_f)
{
    for (int t = 0; t < n_tokens; ++t) {
        nr_linear_vec_f32(
            X + (size_t)t * (size_t)in_f,
            W,
            b,
            Y + (size_t)t * (size_t)out_f,
            in_f,
            out_f);
    }
}

static inline void nr_gelu_exact_inplace_f32(float *x, int n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

static inline float nr_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline void nr_sigmoid_inplace_f32(float *x, int n) {
    for (int i = 0; i < n; ++i) {
        x[i] = nr_sigmoid_f32(x[i]);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* NR_SSB_AVX2_KERNELS_H */
