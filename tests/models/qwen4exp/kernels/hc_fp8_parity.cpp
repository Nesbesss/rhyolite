// Compare the short FP8 down product with the same rows in a wider window and with a CPU witness.
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace K = basalt::kernels;
constexpr int H = 2048, D = 256, C = 4, N = H * C, B = 9;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template <class T>
T* upload(const std::vector<T>& data) {
    T* p = nullptr;
    check(cudaMalloc(&p, data.size() * sizeof(T)));
    check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// Equal input pairs have unit RMS. Opposite down weights cancel exactly, leaving a signed unit in each
// row. SiLU(+/-0.25) quantizes to 448 and -352 in E4M3 at the scale set by the positive maximum.
void witness(const float* x, const uint8_t* down, const uint8_t* up, const float* mixed, double& worst, double& rel) {
    const double scale = 0.25 / (1.0 + std::exp(-0.25)) / 448.0;
    double rank[D];
    for (int j = 0; j < D; ++j) {
        double dot = 0;
        for (int k = 0; k < N; ++k) {
            const uint8_t w = down[j * N + k];
            dot += x[k] * (w == 0x38 ? 1.0 : w == 0xb8 ? -1.0 : 0.0);
        }
        if (std::abs(dot) != 1.0) std::exit(2);
        rank[j] = (dot > 0 ? 448 : -352) * scale;
    }
    for (int i = 0; i < H; ++i) {
        double sum = 0;
        for (int s = 0; s < C; ++s) {
            const int row = s * H + i;
            double dot = 0;
            for (int j = 0; j < D; ++j) dot += rank[j] * (up[row * D + j] == 0x38 ? 0.0625 : -0.0625);
            sum += x[row] / (1.0 + std::exp(-dot));
        }
        const double err = std::abs(sum / C - mixed[i]);
        worst = std::max(worst, err);
        rel = std::max(rel, err / std::max(std::abs(sum / C), 1.e-8));
    }
}

// Compare in-place residual updates and the injection dots with a disjoint nine-column launch. Both
// the block output and the expert combine feed the same encode stage before the down product.
bool check_updates(K::HcFusedArgs a, const float* input, cudaStream_t stream) {
    constexpr int Picks = 8;
    std::mt19937 rng(3491);
    std::vector<float> previous(B * Picks * H), factors(B * Picks);
    std::vector<uint16_t> inject(C * N);
    for (auto& f : previous) f = (int(rng() % 4096) - 2048) / 2048.f;
    for (auto& f : factors) f = (int(rng() % 1024) - 512) / 4096.f;
    for (auto& v : inject) v = (rng() & 1) ? 0x3c00 : 0xbc00;
    auto* p = upload(previous);
    auto* w = upload(factors);
    auto* wi = upload(inject);
    auto* dots = upload(std::vector<float>(B * C));
    a.w_inject = wi;
    a.inject_out = dots;
    a.c_k = Picks;
    a.apply = true;
    bool ok = true;
    for (bool parts : {false, true}) {
        std::vector<float> ref(B * (N + H + C)), got(ref.size());
        for (int n = B; n > 0; --n) {
            const int offset = B - n;
            a.T = n;
            a.R = input + offset * N;
            if (n < B) {
                check(cudaMemcpyAsync(a.R_out, a.R, n * N * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                a.R = a.R_out;
            }
            a.inj_prev = w + offset * C;
            a.bo_prev = parts ? nullptr : p + offset * H;
            a.c_parts = parts ? p + offset * Picks * H : nullptr;
            a.c_shared = parts ? p + offset * H : nullptr;
            a.c_w = w + offset * Picks;
            if (!K::hc_fp8_mix_read(a, stream)) std::exit(2);
            const auto collect = [&](const float* data, int width, int base) {
                check(cudaMemcpyAsync(got.data() + base + offset * width, data, n * width * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
            };
            collect(a.R_out, N, 0);
            collect(a.mixed, H, B * N);
            collect(dots, C, B * (N + H));
            check(cudaStreamSynchronize(stream));
            if (n == B) ref = got;
            for (float f : got) ok &= std::isfinite(f);
            ok &= std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0;
        }
    }
    check(cudaFree(p));
    check(cudaFree(w));
    check(cudaFree(wi));
    check(cudaFree(dots));
    std::printf("FP8 mix in-place block and parts T=1..8 vs separate T=9: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run(bool simple, cudaStream_t stream) {
    std::mt19937 rng(7619);
    const auto sample = [&]() { return (int(rng() >> 8) - 8388608) * 0x1p-22f; };
    std::vector<float> x(B * N), gain(N, 1.f);
    std::vector<uint8_t> down(D * N), up(N * D);
    if (simple) {
        for (int i = 0; i < B * N; i += 2) x[i] = x[i + 1] = (rng() & 1) ? 1.f : -1.f;
        for (int j = 0; j < D; ++j) {
            auto* row = down.data() + j * N;
            for (int k = 0; k < N; k += 2) {
                row[k] = (rng() & 1) ? 0x38 : 0xb8;
                row[k + 1] = row[k] ^ 0x80;
            }
            const int k = j < 2 ? 2 * j : 2 * int(rng() % (N / 2));
            row[k] = 0x38;
            row[k + 1] = 0;
            if (j < 2)
                for (int t = 0; t < B; ++t) x[t * N + k] = x[t * N + k + 1] = j == 0 ? 1.f : -1.f;
        }
        for (auto& v : up) v = (rng() & 1) ? 0x38 : 0xb8;
    } else {
        for (float& v : x) v = sample();
        for (float& v : gain) v = sample();
        for (auto* w : {&up, &down})
            for (auto& v : *w) {
                const auto bits = rng();
                v = uint8_t((bits & 128) | ((bits >> 8) % 112));
            }
    }
    auto* wd = upload(down);
    auto* wu = upload(up);
    auto* sd = upload(std::vector<uint16_t>(D, simple ? 0x3f80 : 0x3a00));
    auto* su = upload(std::vector<uint16_t>(N, simple ? 0x3d80 : 0x3a00));
    K::HcFusedArgs a;
    a.T = B;
    a.n_embd = H;
    a.eps = simple ? 0.f : 1.e-6f;
    a.apply = false;
    auto* input = upload(x);
    a.R_out = upload(std::vector<float>(B * N));
    a.w_norm = upload(gain);
    a.w_down = reinterpret_cast<const uint16_t*>(wd);
    a.w_up = reinterpret_cast<const uint16_t*>(wu);
    a.mixed = upload(std::vector<float>(B * H));
    K::hc_fp8_mix_register(a.w_down, wd, sd);
    K::hc_fp8_mix_register(a.w_up, wu, su);
    std::vector<float> ref(B * H), got(B * H);
    bool ok = true;
    for (int t = B; t >= 1; --t) {
        a.T = t;
        for (int offset : {0, B - t}) {
            a.R = input + offset * N;
            check(cudaMemsetAsync(a.mixed, 0xff, B * H * sizeof(float), stream));
            if (!K::hc_fp8_mix_read(a, stream)) std::exit(2);
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(got.data(), a.mixed, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (t == B) ref = got;
            ok &= std::memcmp(ref.data() + offset * H, got.data(), t * H * sizeof(float)) == 0;
            for (int j = 0; j < B * H; ++j) ok &= (j < t * H) == std::isfinite(got[j]);
            if (t == B) break;
        }
    }
    if (simple) {
        double worst = 0, rel = 0;
        for (int t = 0; t < B; ++t)
            witness(x.data() + t * N, down.data(), up.data(), ref.data() + t * H, worst, rel);
        ok &= worst < 1.e-6;
        std::printf("CPU witness max abs %.9g, max rel %.9g (floor 1e-8)\n", worst, rel);
    }
    if (!simple) ok &= check_updates(a, input, stream);
    uint64_t hash = 14695981039346656037ull;
    for (float v : ref) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        hash = (hash ^ bits) * 1099511628211ull;
    }
    std::printf("GPU reference %016llx, bitwise prefix/suffix check\n", (unsigned long long) hash);
    std::printf("FP8 mix %s T=1..8 vs T=9: %s\n", simple ? "signed units" : "random", ok ? "PASS" : "FAIL");
    for (const void* p : std::vector<const void*>{wd, wu, sd, su, input, a.R_out, a.w_norm, a.mixed})
        check(cudaFree(const_cast<void*>(p)));
    return ok;
}
}  // namespace

int main() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const bool simple = run(true, stream);
    const bool random = run(false, stream);
    check(cudaStreamDestroy(stream));
    return simple && random ? 0 : 1;
}
