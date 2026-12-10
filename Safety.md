# Unsafe Blocks Documentation (`quat_llm`)

This document details all `unsafe` functions, blocks, and expressions across `src/runtime/loader.rs`, `src/network/transformer.rs`, `src/quant/array.rs`, and `src/ffi/c_api.rs`, without repeating source code.

---

## 1. `src/runtime/loader.rs` - `ModelLoader` & `SafeModelLoader`

### `ModelLoader::new` (`unsafe { Mmap::map(&file) }`)
- **Caller & environment preconditions**: The opened `file` must remain valid while `Mmap::map` runs, and the underlying file must not be concurrently truncated or modified in an undefined manner while mapped.
- **Inside `unsafe`**: Maps the open `File` into memory via `Mmap::map(&file)` and maps any error to `QuatError::AllocationFailed`.

### `SafeModelLoader::get_tensor_data` (`unsafe` deserialization over owned bytes)
- **Caller preconditions**: `self.raw_bytes` was validated when loading the file and remains owned by `SafeModelLoader` for the lifetime of the returned `&[u8]` slice.
- **Inside `unsafe`**: Deserializes tensor metadata over `&self.raw_bytes` without leaking memory via `Box::leak`.

---

## 2. `src/quant/array.rs` - `Bit2Array` (Quaternary 2-bit: `00`, `01`, `10`, `11`)

### `Bit2Array::dot_f32_neon` (`#[cfg(target_arch = "aarch64")]`)
- **Caller preconditions**: `self.len == input.len()` and `chunks * 8 <= self.len` (`base_idx + 8` elements exist in `input` and `unpacked`).
- **Inside `unsafe`**: Loads unpacked 2-bit (`00`, `01`, `10`, `11`) quaternary weights and `f32` activations into NEON registers, accumulates products, processes remaining `base_len..self.len` elements in scalar code, and scales by `self.scale`.

### `Bit2Array::dot_f32_avx2` (`#[cfg(target_arch = "x86_64")]`, `#[target_feature(enable = "avx2")]`)
- **Caller preconditions**: Caller verified `is_x86_feature_detected!("avx2")` and `self.len == input.len()`.
- **Inside `unsafe`**: Uses AVX2 intrinsics over 8-element chunks, stores partial sums into `temp: [f32; 8]`, processes remaining `(chunks * 8)..self.len` elements in scalar code, and scales by `self.scale`.

---

## 3. `src/quant/array.rs` — `Bit2Array`

### `Bit2Array::dot_f32_neon` (`#[cfg(target_arch = "aarch64")]` — `unsafe fn` and inner `unsafe` block)
- **Caller preconditions**: The caller must guarantee `self.len == input.len()` and that `chunks * 8 <= self.len` (`base_idx + 8` elements exist in `self.data` and `input` for every `i in 0..chunks`), so `idx = i * 8 + j` and `idx / 4` stay within bounds and `unpacked` (8 elements) has all lanes initialized before SIMD loads.
- **Inside `unsafe`**: Uses `aarch64` NEON intrinsics (`vdupq_n_f32`, `vld1q_f32`, `vfmaq_f32`, `vaddvq_f32`) to unpack 8 quaternary values per chunk, load two 4-float vectors from `unpacked` and two 4-float vectors from `input` at `base_idx` and `base_idx + 4`, accumulate fused multiply-add products, horizontally sum the lane accumulator, process any remaining `base_len..self.len` elements in scalar code, and multiply by `self.scale`. Does not dereference raw pointers outside valid slice bounds or break aliasing/lifetimes.

### `Bit2Array::dot_f32_avx2` (`#[cfg(target_arch = "x86_64")]`, `#[target_feature(enable = "avx2")]` — `unsafe fn` and inner `unsafe` block)
- **Caller preconditions**: The caller must only invoke this function after confirming `is_x86_feature_detected!("avx2")` is true and `self.len == input.len()`, ensuring `idx = i * 8 + j < self.len` (`idx / 4` within `self.data`), all 8 elements of `unpacked` initialized before reading, and AVX2 intrinsics valid under `#[target_feature(enable = "avx2")]`.
- **Inside `unsafe`**: Uses `x86_64` AVX2 intrinsics (`_mm256_setzero_ps`, `_mm256_loadu_ps`, `_mm256_mul_ps`, `_mm256_add_ps`, `_mm256_storeu_ps`) over 8-element chunks (`unpacked` and `input.as_ptr().add(base_idx)`), stores the 256-bit accumulator into `temp` (`[f32; 8]`), sums `temp`, handles trailing elements `chunks * 8..self.len` in scalar code, and scales by `self.scale`.

### `Bit2Array::dot_f32` dispatch blocks (`unsafe { self.dot_f32_neon(input) }` and `unsafe { self.dot_f32_avx2(input) }`)
- **Preconditions**: `self.len == input.len()` is checked upfront (returning `QuatError::DimensionMismatch` otherwise), target architecture matches (`aarch64` or `x86_64`), and for `x86_64`, `is_x86_feature_detected!("avx2")` evaluates to `true`.
- **Inside `unsafe`**: Invokes the architecture-specific `unsafe` dot-product helper and wraps the returned `f32` in `Ok(...)` (falling back to safe `dot_f32_scalar(input)` when AVX2 is not detected).

---

## 4. `src/ffi/c_api.rs` — C FFI Functions

### `bit2_linear_create` (`pub unsafe extern "C" fn`)
- **Caller preconditions**: The caller takes ownership of the returned `*mut Bit2Linear` pointer and must eventually pass it back to `bit2_linear_free` (and not free it via an incompatible mechanism).
- **Inside `unsafe` / body**: Allocates `Bit2Linear::new(in_features, out_features)` in a `Box` and converts it to a raw pointer via `Box::into_raw`.

### `bit2_linear_free` (`pub unsafe extern "C" fn` with inner `unsafe` block)
- **Caller preconditions**: When `ptr` is non-null, it must have been returned by `bit2_linear_create`, be properly aligned for `Bit2Linear`, not have been freed already, and not be aliased or used after `Box::from_raw` drops the allocation.
- **Inside `unsafe`**: Checks `if !ptr.is_null()` and reconstructs/drops the allocation via `let _ = Box::from_raw(ptr);`.

### `bit2_linear_forward` (`pub unsafe extern "C" fn` with inner `unsafe` block)
- **Caller preconditions**: `ptr` must be valid and properly aligned for `Bit2Linear`; `input_ptr` must be valid for reads of `input_len` `f32` elements; `output_ptr` must be valid for writes of `output_len` `f32` elements; and input and output memory regions must not alias each other or `ptr` during the call.
- **Inside `unsafe`**: Checks `ptr`, `input_ptr`, and `output_ptr` for null (returning `QuatStatus::ErrNullPointer` if any is null), converts `ptr` to `&Bit2Linear` via `ptr.as_ref()` (returning `QuatStatus::ErrNullPointer` if `None`), constructs `slice::from_raw_parts(input_ptr, input_len)` and `slice::from_raw_parts_mut(output_ptr, output_len)`, calls `layer.forward(input, output)`, and maps `Ok(())` to `QuatStatus::Success` or `Err(_)` to `QuatStatus::ErrDimMismatch`.

### `quat_transformer_create` (`pub unsafe extern "C" fn`)
- **Caller preconditions**: The caller owns the returned `*mut Bit2Transformer` pointer and must free it once via `quat_transformer_free` when no longer needed.
- **Inside `unsafe` / body**: Constructs `Bit2Transformer::new(vocab_size, hidden_dim, num_layers, num_heads)`, boxes it, and returns `Box::into_raw(Box::new(model))`.

### `quat_transformer_free` (`pub unsafe extern "C" fn` with inner `unsafe` block)
- **Caller preconditions**: When `ptr` is non-null, it must have originated from `quat_transformer_create`, point to an initialized `Bit2Transformer`, not currently be borrowed/aliased, and not be dereferenced after `Box::from_raw` frees it.
- **Inside `unsafe`**: Checks `if !ptr.is_null()` and reclaims/drops the `Bit2Transformer` via `let _ = Box::from_raw(ptr);`.

### `quat_transformer_generate` (`pub unsafe extern "C" fn` with inner `unsafe` block)
- **Caller preconditions**: `model_ptr`, `prompt_ptr`, `out_ptr`, and `out_len` must be non-null and properly aligned for their pointee types when dereferenced/written; `model_ptr` must point to a valid initialized `Bit2Transformer` with no conflicting mutable aliases; `prompt_ptr` must be valid for reads of `prompt_len` `usize` elements; and when `tokens.len() <= out_cap`, `out_ptr` must be valid for writes of `tokens.len()` `usize` elements without overlapping `prompt_ptr` or `out_len`.
- **Inside `unsafe`**: Checks `model_ptr`, `prompt_ptr`, `out_ptr`, and `out_len` for null and obtains `&mut Bit2Transformer` via `model_ptr.as_mut()` (returning `QuatStatus::ErrNullPointer` on failure); builds `prompt` slice via `slice::from_raw_parts(prompt_ptr, prompt_len)`, creates `caches` of length `model.layers.len()`, and calls `model.generate(prompt, max_new_tokens, &mut caches)` (returning `QuatStatus::ErrUnknown` on `Err(_)`). If `tokens.len() > out_cap`, writes `*out_len = tokens.len()` and returns `QuatStatus::ErrDimMismatch`; otherwise constructs `out_slice` via `slice::from_raw_parts_mut(out_ptr, tokens.len())`, copies `&tokens` into `out_slice`, writes `*out_len = tokens.len()`, and returns `QuatStatus::Success`.