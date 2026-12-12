#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/compiler.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

int main() {
    // Qwen4-35B-A3B NVFP4 expert: n_embd=2048, n_ff=512 (32 blocks/row gu, 8 blocks/row down; 36 B/block)
    const int N = 2048, FF = 512;
    const size_t gu_row = (N / 64) * 36;     // 1152 B
    const size_t dn_row = (FF / 64) * 36;    // 288 B
    const size_t up_off = (size_t) FF * gu_row;
    const size_t dn_off = 2 * up_off;
    const size_t blob_sz = dn_off + (size_t) N * dn_row; // 1,769,472 B = 1.77 MB!
    std::printf("expert blob_sz = %zu B (%.2f MB)\n", blob_sz, blob_sz / 1e6);

    // 128 distinct experts (~226 MB > 32 MB Zen 3 L3 cache!) to measure realistic cold-DRAM miss speed
    const int NEX = 128;
    std::vector<uint8_t> blobs((size_t) NEX * blob_sz, 0x35);
    std::vector<uint8_t> act_gu(8 * (N / 32) * 34, 0x12);
    std::vector<uint8_t> act_dn(8 * (FF / 32) * 34, 0x12);
    const void* agu[8]; const void* adn[8];
    std::vector<float> ff_buf(8 * FF), out_buf(8 * N);
    float* ffp[8]; float* outp[8];
    for (int t = 0; t < 8; ++t) {
        agu[t] = act_gu.data() + t * (N / 32) * 34;
        adn[t] = act_dn.data() + t * (FF / 32) * 34;
        ffp[t] = ff_buf.data() + t * FF;
        outp[t] = out_buf.data() + t * N;
    }
    basalt::kernels::cpu::SwiGlu glu{};
    for (int nth : {4, 6, 8, 10, 12}) {
        for (int nt : {1, 2, 4}) {
            std::atomic<int> phase{0}, done{0};
            std::atomic<bool> stop{false};
            int cur_ex = 0;
            std::vector<std::thread> ts;
            auto work = [&](int tid, int ex) {
                const uint8_t* b = blobs.data() + (size_t) ex * blob_sz;
                int g0 = FF * tid / nth, g1 = FF * (tid + 1) / nth;
                basalt::kernels::cpu::nvfp4_256_gu_rows(b, gu_row, up_off, N, 1.0f, 1.0f, glu, agu, nt, ffp, g0, g1);
                int d0 = N * tid / nth, d1 = N * (tid + 1) / nth;
                basalt::kernels::cpu::nvfp4_256_down_rows(b + dn_off, dn_row, FF, 1.0f, adn, nt, outp, d0, d1);
            };
            for (int t = 1; t < nth; ++t) {
                ts.emplace_back([&, t] {
                    int seen = 0;
                    while (true) {
                        int p;
                        while ((p = phase.load(std::memory_order_acquire)) == seen) {
                            if (stop.load(std::memory_order_relaxed)) return;
                            basalt::platform::cpu_relax();
                        }
                        seen = p;
                        work(t, cur_ex);
                        done.fetch_add(1, std::memory_order_release);
                    }
                });
            }
            // Warmup
            for (int i = 0; i < 16; ++i) {
                cur_ex = i % NEX;
                done.store(0, std::memory_order_relaxed);
                phase.fetch_add(1, std::memory_order_release);
                work(0, cur_ex);
                while (done.load(std::memory_order_acquire) < nth - 1) basalt::platform::cpu_relax();
            }
            const int reps = 128;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) {
                cur_ex = i % NEX;
                done.store(0, std::memory_order_relaxed);
                phase.fetch_add(1, std::memory_order_release);
                work(0, cur_ex);
                while (done.load(std::memory_order_acquire) < nth - 1) basalt::platform::cpu_relax();
            }
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            stop.store(true, std::memory_order_release);
            for (auto& th : ts) th.join();
            std::printf("threads=%2d nt=%d: %6.1f us/expert (%.1f GB/s)\n", nth, nt, us, blob_sz / (us * 1e3));
        }
    }
    return 0;
}
