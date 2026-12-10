# quat_llm 🚀

`quat_llm` is a high-performance, lightweight 2-bit quantized LLM inference engine built from scratch in **Rust**, with seamless bindings for **Python (PyO3)**, **C**, **C++**, and **C#**. It drastically reduces memory footprint and maximizes CPU throughput through custom bit-packing and low-level optimization.

---

## ⚡ Key Features

- **Extreme Memory Efficiency**: Packs 4 values into a single byte using custom 2-bit quantization (`Bit2Array`), drastically reducing RAM usage compared to FP32/FP16.
- **Blazing Fast Inference**: Cache-optimized parallel execution engine leveraging Rayon for multi-threaded matrix-vector dot products and chunk-based processing.
- **Cross-Language Support**: Seamlessly integrate the engine into Rust, Python, C, C++, and C#.
- **Modular Architecture**: Includes clean, robust implementations of Tokenizer, Embedding, RMSNorm, Softmax, RoPE, and Attention with KV-Caching.
- **Production-Grade Robustness**: Built-in comprehensive test suites covering functional behavior, long autoregressive generation loops, and high-concurrency Rayon stress tests.
- **Stable SIMD Optimization**: Hardware-accelerated AVX2 intrinsics running on stable Rust for maximum execution speed without requiring nightly features.
- **Asynchronous Streaming**: Non-blocking token generation and real-time streaming capabilities powered by Tokio channels.
- **Standardized Weight Loading**: Seamless integration with `safetensors` for secure and efficient model loading.
- **Group-Wise Block Quantization**: Advanced block-level scaling for 2-bit arrays to significantly mitigate precision loss during low-bit weight quantization.
- **Pre-Allocated & Efficient KV Caching**: Optimized, memory-safe sliding-window/pre-allocated caching mechanisms designed to accelerate long autoregressive inference loops.
- **Mixed-Precision Layer Support**: Seamless integration supporting both ultra-dense 2-bit quaternary weights and high-precision direct FP32 layers for critical network paths.
- **Cross-Platform SIMD Acceleration**: Native hardware-accelerated AVX2 and ARM NEON instruction sets for maximum mathematical throughput.
- **High-Concurrency Rayon Stress Testing**: Robust parallel inference verification ensuring thread-safe operations under intense concurrent workloads.
- **Advanced Sampling & Generation Config**: Configurable sampling pipeline featuring temperature scaling, top-k, top-p (nucleus) filtering, repetition penalty, and fast deterministic/pseudo-random selection via `FastRng`.
- **Activation Quantization (`QuantAct`)**: Optional block-wise activation quantization (`act_block_size` and `act_clip_ratio`) inside `MixedPrecisionLayer` for `Bit2` and `Block2` layers to further cut memory bandwidth overhead.
- **Complete Transformer Primitives & Prefill**: Full autoregressive generation loop with prompt prefill, causal masking, RMSNorm, and Grouped-Query / Multi-Query Attention (GQA/MQA).
- **Safe C ABI & Multi-Layer Cache Support**: Validated raw-pointer C API (`QuatStatus` error codes, `quat_transformer_create`, `quat_transformer_generate`, `quat_transformer_free`) managing per-layer KV caches cleanly across FFI boundaries.

---

# Directory Tree & File Guide

```text
quat_llm/
├── Cargo.toml
├── Safety.md
├── src/
│   ├── lib.rs
│   ├── core/
│   │   ├── mod.rs
│   │   ├── error.rs
│   │   └── ops.rs
│   ├── quant/
│   │   ├── mod.rs
│   │   ├── bit2.rs
│   │   ├── array.rs
│   │   └── model.rs
│   ├── network/
│   │   ├── mod.rs
│   │   ├── kv_cache.rs
│   │   ├── attention.rs
│   │   └── transformer.rs
│   ├── runtime/
│   │   ├── mod.rs
│   │   ├── loader.rs
│   │   ├── tokenizer.rs
│   │   ├── sampling.rs
│   │   └── generate.rs
│   └── ffi/
│       ├── mod.rs
│       ├── c_api.rs
│       └── py_api.rs
├── tests/
│   └── prop_quat_llm.rs
└── examples/
    ├── quaternary_quant.rs
    ├── kv_cache_and_ops.rs
    └── tokenizer_and_sampling.rs
```

## Root Files

* **`Cargo.toml`**: Defines package metadata, dependencies (`memmap2`, `safetensors`, `rayon`, `tokio`, `proptest`, etc.), and crate/example/test targets.
* **`Safety.md`**: Documents every `unsafe` block and function, caller preconditions, invariants, and memory-safety guarantees across the library.
* **`src/lib.rs`**: Declares the top-level modules (`core`, `quant`, `network`, `runtime`, `ffi`), re-exports key types, and contains unit, stress, and benchmark tests.

## `src/core/` — Core Error Handling & Tensor Math

* **`src/core/mod.rs`**: Declares and re-exports core error and math modules.
* **`src/core/error.rs`**: Defines `QuatError` (`DimensionMismatch`, `EmptyInput`, `InvalidPointer`, `NullPointer`, `AllocationFailed`, `InvalidData`) and the `Result<T>` type alias.
* **`src/core/ops.rs`**: Implements core neural and transformer math routines, including `softmax`, `rms_norm`, `silu`, and rotary embeddings (`apply_rope`).

## `src/quant/` — 2-Bit Quaternary Quantization (`00`, `01`, `10`, `11`)

* **`src/quant/mod.rs`**: Declares and re-exports 2-bit quaternary types, packed arrays, and quantized/mixed-precision layers.
* **`src/quant/bit2.rs`**: Defines `Bit2Val` (`00`, `01`, `10`, `11`) and symmetric/affine 2-bit quantization and dequantization helpers.
* **`src/quant/array.rs`**: Implements packed 2-bit storage (`Bit2Array` for ~75% storage savings vs. `f32`), block quantization (`BlockQuantizedArray`), quantized activations (`QuantizedActivations`), and dot products (scalar plus NEON/AVX2 paths).
* **`src/quant/model.rs`**: Implements `Bit2Linear` (standard, block-quantized, and quantized-activation forward passes) and `MixedPrecisionLayer` (`Block2` weights and activation quantization).

## `src/network/` — Attention, KV Cache & Transformer

* **`src/network/mod.rs`**: Declares and re-exports KV cache, attention, and transformer modules.
* **`src/network/kv_cache.rs`**: Defines the `KvCache` trait along with `KVCache`, `StaticKVCache`, and `EfficientKVCache` for appending and reading key/value tensors.
* **`src/network/attention.rs`**: Implements `Bit2MultiHeadAttention` with Q/K/V projections, RoPE, `KvCache` integration, tiled attention, and GQA/causal/prefill routines.
* **`src/network/transformer.rs`**: Implements `Bit2Transformer` and transformer blocks with embeddings, RMSNorm, attention, FFN layers, `lm_head`, byte-slice weight loading, and forward passes.

## `src/runtime/` — Loaders, Tokenization, Sampling & Generation

* **`src/runtime/mod.rs`**: Declares and re-exports runtime loading, tokenization, sampling, and generation APIs.
* **`src/runtime/loader.rs`**: Implements memory-mapped loading (`ModelLoader`) and SafeTensors loading/conversion (`SafeModelLoader`, `OwnedSafeModelLoader`) into `f32` and 2-bit arrays without `Box::leak`.
* **`src/runtime/tokenizer.rs`**: Implements `Tokenizer` for vocabulary management, special tokens, encoding text to token IDs, and decoding IDs back to text.
* **`src/runtime/sampling.rs`**: Implements `FastRng` and `sample_with_rng` with temperature, top-k, top-p, and repetition penalty.
* **`src/runtime/generate.rs`**: Implements `GenerationConfig`, `should_stop`, and autoregressive or streaming text generation (`generate`, `generate_with_config`, `generate_stream`, `generate_stream_with_config`).

## `src/ffi/` — C & Python Bindings

* **`src/ffi/mod.rs`**: Declares and exposes foreign function interface modules.
* **`src/ffi/c_api.rs`**: Provides `extern "C"` entry points and `QuatStatus` codes for creating, running, and freeing quantized layers and transformers from native code.
* **`src/ffi/py_api.rs`**: Provides Python bindings (`PyQuatTransformer`) for running generation from Python.

## `tests/` & `examples/` — Property Tests & Runnable Examples

* **`tests/prop_quat_llm.rs`**: Property-based tests (`proptest`) checking invariants for 2-bit values, `Bit2Array`, `BlockQuantizedArray`, `QuantizedActivations`, core ops, `KvCache`, `sample_with_rng`, and `Tokenizer`.
* **`examples/quaternary_quant.rs`**: Runnable example showing 2-bit (`00`, `01`, `10`, `11`) encoding, ~75% memory savings, block quantization, and dot products with `println!` output.
* **`examples/kv_cache_and_ops.rs`**: Runnable example showing `softmax`, `rms_norm`, `silu`, `apply_rope`, and `KvCache` operations with `println!` output.
* **`examples/tokenizer_and_sampling.rs`**: Runnable example showing `Tokenizer` encode/decode and `sample_with_rng` under `GenerationConfig` with `println!` output.

---

### Runtime, Quantization & C API Safety Overview

This set of `quat_llm` modules covers memory-mapped model loading (`src/runtime/loader.rs`), transformer KV-cache forwarding (`src/network/transformer.rs`), SIMD/scalar dot products (`src/quant/array.rs`), and C-compatible FFI lifecycle and inference functions (`src/ffi/c_api.rs`).

- **Model loading & quantization**: `ModelLoader::new` opens a file for `memmap2::Mmap`, `convert_and_load_linear_layer` reinterprets `f32` tensor bytes into `Bit2Array` rows, and `Bit2Array::dot_f32` dispatches to architecture-specific SIMD (`aarch64` NEON, `x86_64` AVX2) with a scalar fallback.
- **Transformer forward pass**: `Bit2Transformer::forward` indexes `caches: &mut [C]` per layer and casts `*mut C` to `*mut KVCache` for each layer's attention pass.
- **C FFI API**: `bit2_linear_create`, `bit2_linear_free`, `bit2_linear_forward`, `quat_transformer_create`, `quat_transformer_free`, and `quat_transformer_generate` expose heap-allocated objects and raw pointer/slice operations using `QuatStatus`.
- **Safety model**: Every `unsafe` block and `unsafe` function relies on strict caller invariants (pointer non-nullness and alignment, slice bounds and lifetimes, non-overlapping/non-aliased mutable borrows, valid `#[repr(transparent)]`/layout-compatible cache types, runtime CPU feature checks, and single-free ownership). See [`SAFETY.md`](SAFETY.md) for the detailed breakdown.

---

## 📊 Performance & Testing (Stress Tests)

| # | Test Name (`tests::...`) | Benchmark Label | Measured Time | Status |
| - | --- | --- | --- | --- |
| 1 | `benchmark_block_quantized_array` | `BlockQuantizedArray Creation` | `5.3µs` | `ok` |
| 2 | *(part of `benchmark_block_quantized_array`)* | `BlockQuantizedArray Check` | `100ns` | *(part of #1)* |
| 3 | `benchmark_efficient_kv_cache` | `EfficientKVCache 100 appends/gets` | `14.6µs` | `ok` |
| 4 | `stress_test_large_dot_product` | `stress_test_large_dot_product` | `574µs` | `ok` |
| 5 | `bench_unified_kv_cache_and_ops` | `bench_unified_kv_cache_and_ops` | `1.0814ms` | `ok` |
| 6 | `test_advanced_sampling_penalties_and_rng` | `Bit2Transformer::sample_advanced 500x` | `1.349ms` | `ok` |
| 7 | `test_bit2_linear` | `test_bit2_linear` | `939.5µs` | `ok` |
| 8 | `test_block_quantized_array` | `test_block_quantized_array` | `1.3µs` | `ok` |
| 9 | `test_bit2_array_and_quantization` | `test_bit2_array_and_quantization` | `3.5µs` | `ok` |
| 10 | `bench_load_weights_from_bytes_quaternary` | `bench_load_weights_from_bytes_quaternary` | `9.4397ms` | `ok` |
| 11 | `test_embedding` | `test_embedding` | `23µs` | `ok` |
| 12 | `test_block_quantized_array_dot_accuracy` | `BlockQuantizedArray::dot 1000x (dim=128)` | `4.2796ms` | `ok` |
| 13 | `test_ops_math` | `test_ops_math` | `3.7µs` | `ok` |
| 14 | `test_tokenizer` | `test_tokenizer` | `140µs` | `ok` |
| 15 | `test_transformer_forward_pass` | `test_transformer_forward_pass` | `1.0427ms` | `ok` |
| 16 | `stress_test_concurrent_parallel_inference` | `stress_test_concurrent_parallel_inference (16 threads)` | `20.1772ms` | `ok` |
| 17 | `test_generate_stream` | `test_generate_stream` | `7.3217ms` | `ok` |
| 18 | `bench_generate_with_config_and_sampling` | `bench_generate_with_config_and_sampling` | `27.6541ms` | `ok` |
| 19 | `test_c_api_end_to_end_generation` | `C API quat_transformer_generate` | `18.9216ms` | `ok` |
| 20 | `test_mixed_precision_block2_and_act_quantization` | `MixedPrecisionLayer Block2 + QuantAct 500x` | `48.6943ms` | `ok` |
| 21 | `benchmark_mixed_precision_layer` | `MixedPrecisionLayer 1000 forwards` | `69.8936ms` | `ok` |
| 22* | `stress_test_long_autoregressive_loop` | `stress_test_long_autoregressive_loop (200 steps)` | `390.515ms` | `ok` |

# With release:

| # | Test Name (`tests::...`) | Benchmark Label | Measured Time | Status |
| - | --- | --- | --- | --- |
| 1 | `benchmark_block_quantized_array` | `BlockQuantizedArray Creation` | `8.3µs` | `ok` |
| 2 | *(part of `benchmark_block_quantized_array`)* | `BlockQuantizedArray Check` | `100ns` | *(part of #1)* |
| 3 | `benchmark_efficient_kv_cache` | `EfficientKVCache 100 appends/gets` | `2.2µs` | `ok` |
| 4 | `stress_test_large_dot_product` | `stress_test_large_dot_product` | `62.4µs` | `ok` |
| 5 | `test_bit2_array_and_quantization` | `test_bit2_array_and_quantization` | `1.6µs` | `ok` |
| 6 | `test_advanced_sampling_penalties_and_rng` | `Bit2Transformer::sample_advanced 500x` | `49.6µs` | `ok` |
| 7 | `bench_unified_kv_cache_and_ops` | `bench_unified_kv_cache_and_ops` | `969.9µs` | `ok` |
| 8 | `bench_load_weights_from_bytes_quaternary` | `bench_load_weights_from_bytes_quaternary` | `1.0601ms` | `ok` |
| 9 | `test_bit2_linear` | `test_bit2_linear` | `740.1µs` | `ok` |
| 10 | `test_block_quantized_array` | `test_block_quantized_array` | `500ns` | `ok` |
| 11 | `test_block_quantized_array_dot_accuracy` | `BlockQuantizedArray::dot 1000x (dim=128)` | `168.9µs` | `ok` |
| 12 | `benchmark_mixed_precision_layer` | `MixedPrecisionLayer 1000 forwards` | `2.7172ms` | `ok` |
| 13 | `test_embedding` | `test_embedding` | `100ns` | `ok` |
| 14 | `stress_test_concurrent_parallel_inference` | `stress_test_concurrent_parallel_inference (16 threads)` | `3.6439ms` | `ok` |
| 15 | `test_ops_math` | `test_ops_math` | `100ns` | `ok` |
| 16 | `bench_generate_with_config_and_sampling` | `bench_generate_with_config_and_sampling` | `4.2363ms` | `ok` |
| 17 | `test_tokenizer` | `test_tokenizer` | `44.4µs` | `ok` |
| 18 | `test_generate_stream` | `test_generate_stream` | `1.3624ms` | `ok` |
| 19 | `test_transformer_forward_pass` | `test_transformer_forward_pass` | `139.4µs` | `ok` |
| 20 | `test_c_api_end_to_end_generation` | `C API quat_transformer_generate` | `2.8349ms` | `ok` |
| 21 | `test_mixed_precision_block2_and_act_quantization` | `MixedPrecisionLayer Block2 + QuantAct 500x` | `9.1631ms` | `ok` |
| 22* | `stress_test_long_autoregressive_loop` | `stress_test_long_autoregressive_loop (200 steps)` | `87.0445ms` | `ok` |

---

## Examples (`examples/`)

### 1. `kv_cache_and_ops.rs` — Core Ops & Unified `KvCache`
* **Run:** `cargo run --example kv_cache_and_ops`
* **What it does:** Executes foundational LLM tensor operations on sample vectors—computing Softmax probabilities, RMSNorm, SiLU activation, and RoPE positional rotation at `pos=3`. It then appends `k` and `v` vectors across 3 sequential steps (`step=0..2`) and retrieves the cached keys at `t=1` to verify identical length and output across `dynamic`, `static`, and `efficient` KV cache implementations.

### 2. `quaternary_quant.rs` — Quaternary (2-bit) Quantization & Dot Products
* **Run:** `cargo run --example quaternary_quant`
* **What it does:** Compresses 16 `f32` weights (`64 B`) into a packed 2-bit quaternary representation (`4 B`, `~87.5%` memory savings), displays sample 2-bit codes (`00`, `01`, `10`, `11`) alongside their dequantized values, and benchmarks dot product accuracy against the `f32` reference across `Bit2Array`, `BlockQuantizedArray` (`bs=4`), and `QuantizedActivations` (`2-bit x 2-bit`).

### 3. `tokenizer_and_sampling.rs` — Tokenizer & Sampling
* **Run:** `cargo run --example tokenizer_and_sampling`
* **What it does:** Initializes a vocabulary of size 5 to encode `"hello quat llm!"` into token IDs (`[1, 3, 4, 5, 6, 2]`) and decode it back to text. It then runs a 5-step autoregressive token sampling loop (`temp=0.80`, `top_k=3`, `top_p=0.90`, `rep_penalty=1.15`) over sample logits, logging the selected token and accumulated `prior_generated` history at each step.

---

## 🛠️ Project Structure

- `src/bit2.rs` / `array.rs` — 2-bit value definitions and ultra-dense memory packing.
- `src/ops.rs` — Mathematical primitives (Softmax, custom quantized dot-products).
- `src/attention.rs` — Attention mechanism implementation.
- `src/model.rs` — Linear layers and model primitives (`Bit2Linear`).
- `src/transformer.rs` — Core transformer inference loop.
- `src/tokenizer.rs` — Tokenizer logic.
- `src/lib.rs` — Main crate root & comprehensive test suites.

---

## 🔌 Multi-Language Usage Examples

### 1. Rust
Add this to your `Cargo.toml`:
```toml
[dependencies]
quat_llm = "1.4.0" 
```

Usage in Rust code:
```rust
use quat_llm::network::kv_cache::KVCache;
use quat_llm::network::transformer::Bit2Transformer;

fn main() {
    let vocab_size = 1000;
    let hidden_dim = 128;
    let num_layers = 2;
    let num_heads = 4;

    let mut model = Bit2Transformer::new(vocab_size, hidden_dim, num_layers, num_heads);
    let mut cache = vec![KVCache::new(); num_layers];

    let token_id = 5;
    let pos = 0;

    let logits = model.forward(token_id, pos, &mut cache).unwrap();
    println!("Output logits length: {}", logits.len());
}
```

### Advanced Sampling & Mixed-Precision Layer Example:
```rust
use quat_llm::network::transformer::Bit2Transformer;
use quat_llm::quant::array::BlockQuantizedArray;
use quat_llm::quant::model::{LayerWeightType, MixedPrecisionLayer};

fn main() {
    // 1. Advanced sampling with repetition penalty, top-k, and top-p
    let logits = vec![0.2_f32, 4.8, 4.3, 1.1];
    let generated_history = vec![1, 1];
    let next_token = Bit2Transformer::sample_advanced(
        &logits,
        0.7,
        3,
        0.9,
        1.5,
        &generated_history,
    )
    .unwrap();
    println!("Sampled token ID: {}", next_token);

    // 2. MixedPrecisionLayer with Block2 weights and activation quantization
    let rows = vec![BlockQuantizedArray::new(64, 32); 16];
    let mut layer = MixedPrecisionLayer {
        weight_type: LayerWeightType::Block2(rows),
        quantize_activations: true,
        act_block_size: 32,
        act_clip_ratio: 0.95,
    };

    let input = vec![0.5_f32; 64];
    let mut output = vec![0.0_f32; 16];
    layer.forward(&input, &mut output).unwrap();
    println!("Layer output len: {}", output.len());
}
```
---

### Asynchronous Streaming Example:
```rust
use quat_llm::network::kv_cache::KVCache;
use quat_llm::network::transformer::Bit2Transformer;
use tokio::sync::mpsc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vocab_size = 50;
    let hidden_dim = 16;
    let num_layers = 1;
    let num_heads = 2;

    let mut transformer = Bit2Transformer::new(vocab_size, hidden_dim, num_layers, num_heads);
    let mut cache = vec![KVCache::new(); num_layers];
    let prompt_tokens = vec![1, 2, 3];

    let (tx, mut rx) = mpsc::channel(10);

    // Asynchronous token generation and streaming
    transformer.generate_stream(&prompt_tokens, 5, &mut cache, tx).await?;

    // Consume generated tokens as they arrive
    while let Some(token) = rx.recv().await {
        assert!(token < vocab_size, "Generated token ID out of vocabulary range");
        println!("Streamed token ID: {}", token);
    }

    Ok(())
}
```

---

### 2. Python (via PyO3)

After building the Python wheel, you can import and use it directly:

```python
import quat_llm

model = quat_llm.PyQuatTransformer(vocab_size=1000, hidden_dim=128)
```

### 3. C (FFI / C-API)

Using the C-compatible FFI bindings (`extern "C"`):

```c
#include <stdio.h>
#include <stddef.h>

extern void* quat_transformer_create(size_t vocab_size, size_t hidden_dim, size_t num_layers, size_t num_heads);
extern int quat_transformer_generate(
    void* model_ptr,
    const size_t* prompt_ptr,
    size_t prompt_len,
    size_t max_new_tokens,
    size_t* out_ptr,
    size_t out_cap,
    size_t* out_len
);
extern void quat_transformer_free(void* model_ptr);

int main(void) {
    void* model = quat_transformer_create(1000, 128, 2, 4);
    if (!model) {
        return 1;
    }

    size_t prompt[3] = {1, 2, 3};
    size_t out_tokens[16] = {0};
    size_t out_len = 0;

    int status = quat_transformer_generate(model, prompt, 3, 8, out_tokens, 16, &out_len);
    printf("Status: %d, generated tokens: %zu\n", status, out_len);

    quat_transformer_free(model);
    return 0;
}
```

### 4. C++

Using the C-compatible export inside C++:

```cpp
#include <iostream>
#include <vector>
#include <cstddef>

extern "C" {
    void* quat_transformer_create(size_t vocab_size, size_t hidden_dim, size_t num_layers, size_t num_heads);
    int quat_transformer_generate(
        void* model_ptr,
        const size_t* prompt_ptr,
        size_t prompt_len,
        size_t max_new_tokens,
        size_t* out_ptr,
        size_t out_cap,
        size_t* out_len
    );
    void quat_transformer_free(void* model_ptr);
}

int main() {
    void* model = quat_transformer_create(1000, 128, 2, 4);
    if (!model) {
        return 1;
    }

    std::vector<size_t> prompt = {1, 2, 3};
    std::vector<size_t> out_tokens(16, 0);
    size_t out_len = 0;

    int status = quat_transformer_generate(
        model,
        prompt.data(),
        prompt.size(),
        8,
        out_tokens.data(),
        out_tokens.size(),
        &out_len
    );

    std::cout << "Status: " << status << ", generated tokens: " << out_len << std::endl;
    quat_transformer_free(model);
    return 0;
}
```

### 5. C# (.NET P/Invoke)

Interop with the compiled dynamic library (`.dll` / `.so`):

```csharp
using System;
using System.Runtime.InteropServices;

class Program
{
    private const string LibName = "quat_llm.dll";

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr quat_transformer_create(UIntPtr vocabSize, UIntPtr hiddenDim, UIntPtr numLayers, UIntPtr numHeads);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    private static extern int quat_transformer_generate(
        IntPtr modelPtr,
        [In] UIntPtr[] promptPtr,
        UIntPtr promptLen,
        UIntPtr maxNewTokens,
        [Out] UIntPtr[] outPtr,
        UIntPtr outCap,
        out UIntPtr outLen
    );

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    private static extern void quat_transformer_free(IntPtr modelPtr);

    static void Main()
    {
        IntPtr model = quat_transformer_create((UIntPtr)1000, (UIntPtr)128, (UIntPtr)2, (UIntPtr)4);
        if (model == IntPtr.Zero) return;

        UIntPtr[] prompt = { (UIntPtr)1, (UIntPtr)2, (UIntPtr)3 };
        UIntPtr[] outTokens = new UIntPtr[16];
        int status = quat_transformer_generate(
            model,
            prompt,
            (UIntPtr)prompt.Length,
            (UIntPtr)8,
            outTokens,
            (UIntPtr)outTokens.Length,
            out UIntPtr outLen
        );

        Console.WriteLine($"Status: {status}, generated tokens: {outLen}");
        quat_transformer_free(model);
    }
}
```

---

## 🚀 Getting Started & Testing (Rust)

Run tests (including stress and performance benchmarks):

```bash
cargo test -- --nocapture
```

```bash
cargo test --release -- --nocapture
```

---

## 📄 License & Commercial Use Notice

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. 

### What this means:
- You are free to use, modify, and share this software under the terms of the AGPL-3.0.
- **Copyleft clause**: If you modify the code and run it as a network service (e.g., via a cloud API), you must make the source code of your modified version available to your users under the same license.

### 💼 Commercial Licensing
If you intend to use `qllm` in a proprietary commercial product, SaaS, or closed-source environment without being bound by the copyleft requirements of AGPL-3.0, **dual-licensing options are available**. 

Please reach out via email at **strahinjastojanovic826@gmail.com** to discuss a commercial license.