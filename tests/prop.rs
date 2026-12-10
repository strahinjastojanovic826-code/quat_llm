// tests/prop_quat_llm.rs
// Property-based tests for `quat_llm` quaternary (2-bit: 00, 01, 10, 11) quantization,
// array/block dot products, core ops, KV cache invariants, and sampling.

use proptest::prelude::*;
use quat_llm::core::error::QuatError;
use quat_llm::core::ops::{apply_rope, rms_norm, silu, softmax};
use quat_llm::network::kv_cache::{EfficientKVCache, KVCache, KvCache, StaticKVCache};
use quat_llm::quant::array::{Bit2Array, BlockQuantizedArray, QuantizedActivations};
use quat_llm::quant::bit2::Bit2Val;
use quat_llm::runtime::sampling::{sample_with_rng, FastRng};
use quat_llm::runtime::tokenizer::Tokenizer;

fn finite_f32_vec(min_len: usize, max_len: usize, bound: f32) -> impl Strategy<Value = Vec<f32>> {
    prop::collection::vec(-bound..=bound, min_len..=max_len)
        .prop_filter("all finite", |v| v.iter().all(|x| x.is_finite()))
}

proptest! {
    #[test]
    fn prop_bit2val_u8_roundtrip_and_2bit_mask(raw in any::<u8>()) {
        let q = Bit2Val::from_u8(raw);
        let masked = raw & 0b11;
        let expected = match masked {
            0b00 => Bit2Val::Val00,
            0b01 => Bit2Val::Val01,
            0b10 => Bit2Val::Val10,
            _ => Bit2Val::Val11,
        };
        prop_assert_eq!(q, expected);
        prop_assert_eq!(q as u8, masked);
        prop_assert!(q.to_f32().is_finite());
    }

    #[test]
    fn prop_bit2val_quantize_and_affine_roundtrip(
        val in -100.0f32..=100.0f32,
        scale in 0.001f32..=50.0f32,
        zp in 0.0f32..=3.0f32,
    ) {
        let q = Bit2Val::quantize(val, scale);
        prop_assert!(q.to_f32().is_finite());

        let q_aff = Bit2Val::quantize_affine(val, scale, zp);
        let recon = q_aff.to_f32_affine(scale, zp);
        prop_assert!(recon.is_finite());
    }

    #[test]
    fn prop_bit2array_get_set_and_dot_f32(
        vals in finite_f32_vec(1, 128, 10.0),
        query in finite_f32_vec(1, 128, 10.0),
    ) {
        let n = vals.len().min(query.len());
        let w_slice = &vals[..n];
        let x_slice = &query[..n];

        let mut arr = Bit2Array::from_f32_slice(w_slice);
        prop_assert_eq!(arr.len, n);

        // Verify get/set consistency across all indices.
        for i in 0..n {
            let item = arr.get(i);
            prop_assert!(item.is_some());
            let current = item.unwrap();
            arr.set(i, current).unwrap();
            prop_assert_eq!(arr.get(i), Some(current));
        }
        prop_assert_eq!(arr.get(n), None);

        let dot_res = arr.dot_f32(x_slice);
        prop_assert!(dot_res.is_ok());
        prop_assert!(dot_res.unwrap().is_finite());

        // Mismatched dimensions must return DimensionMismatch.
        let wrong_len_input = vec![1.0f32; n + 1];
        let err = arr.dot_f32(&wrong_len_input).unwrap_err();
        prop_assert_eq!(
            err,
            QuatError::DimensionMismatch {
                expected: n,
                got: n + 1,
            }
        );
    }

    #[test]
    fn prop_block_quantized_and_quantized_activations_dot(
        weights in finite_f32_vec(1, 96, 8.0),
        activations in finite_f32_vec(1, 96, 8.0),
        block_size in 1usize..=64,
        clip_ratio in 0.0f32..=0.25f32,
    ) {
        let n = weights.len().min(activations.len());
        let w = &weights[..n];
        let a = &activations[..n];

        let bq = BlockQuantizedArray::from_f32_slice_calibrated(w, block_size, clip_ratio);
        prop_assert_eq!(bq.len, n);

        let d_f32 = bq.dot(a).unwrap();
        prop_assert!(d_f32.is_finite());

        let q_act = QuantizedActivations::from_f32_slice(a, block_size, clip_ratio);
        prop_assert_eq!(q_act.len, n);

        let d_q = bq.dot_quantized_activations(&q_act).unwrap();
        prop_assert!(d_q.is_finite());
    }

    #[test]
    fn prop_softmax_probability_simplex(mut logits in finite_f32_vec(1, 64, 20.0)) {
        softmax(&mut logits).unwrap();
        let mut sum = 0.0f32;
        for &p in &logits {
            prop_assert!(p.is_finite());
            prop_assert!(p >= 0.0 && p <= 1.0 + 1e-5);
            sum += p;
        }
        prop_assert!((sum - 1.0).abs() < 1e-4, "softmax sum was {sum}");
    }

    #[test]
    fn prop_rms_norm_and_silu_finite(
        input in finite_f32_vec(1, 64, 15.0),
        weight in finite_f32_vec(1, 64, 5.0),
    ) {
        let n = input.len().min(weight.len());
        let x = &input[..n];
        let w = &weight[..n];
        let mut out = vec![0.0f32; n];

        rms_norm(x, w, &mut out, 1e-5).unwrap();
        for &v in &out {
            prop_assert!(v.is_finite());
        }

        for &v in x {
            let s = silu(v);
            prop_assert!(s.is_finite());
        }
    }

    #[test]
    fn prop_apply_rope_preserves_length_for_even_head_dim(
        half_dim in 1usize..=16,
        num_heads in 1usize..=4,
        pos in 0usize..=128,
    ) {
        let head_dim = half_dim * 2;
        let mut vec = vec![1.0f32; head_dim * num_heads];
        apply_rope(&mut vec, pos, head_dim).unwrap();
        prop_assert_eq!(vec.len(), head_dim * num_heads);
        for &v in &vec {
            prop_assert!(v.is_finite());
        }
    }

    #[test]
    fn prop_kv_caches_append_and_retrieve(
        dim in 2usize..=32,
        steps in 1usize..=16,
    ) {
        let max_seq = steps + 2;
        let mut dyn_cache = KVCache::new();
        let mut static_cache = StaticKVCache::new(max_seq, dim);
        let mut eff_cache = EfficientKVCache::new(max_seq, dim);

        for pos in 0..steps {
            let k_data: Vec<f32> = (0..dim).map(|d| (pos * dim + d) as f32 * 0.1).collect();
            let v_data: Vec<f32> = (0..dim).map(|d| (pos * dim + d) as f32 * -0.1).collect();

            dyn_cache.append_kv(&k_data, &v_data, pos).unwrap();
            static_cache.append_kv(&k_data, &v_data, pos).unwrap();
            eff_cache.append_kv(&k_data, &v_data, pos).unwrap();
        }

        prop_assert_eq!(dyn_cache.len(), steps);
        prop_assert_eq!(static_cache.len(), steps);
        prop_assert_eq!(eff_cache.len(), steps);

        let last_pos = steps - 1;
        let dk = dyn_cache.get_k_at(last_pos, dim).unwrap();
        let sk = static_cache.get_k_at(last_pos, dim).unwrap();
        let ek = eff_cache.get_k_at(last_pos, dim).unwrap();

        prop_assert_eq!(dk.len(), dim);
        prop_assert_eq!(sk.len(), dim);
        prop_assert_eq!(ek.len(), dim);
    }

    #[test]
    fn prop_sampling_returns_valid_token_index(
        logits in finite_f32_vec(1, 64, 10.0),
        temp in 0.0f32..=2.0f32,
        top_k in 0usize..=64,
        top_p in 0.1f32..=1.0f32,
        rep_penalty in 1.0f32..=2.0f32,
        seed in any::<u64>(),
    ) {
        let mut rng = FastRng::from_seed(seed);
        let generated = vec![0usize; logits.len().min(3)];
        let idx = sample_with_rng(
            &logits,
            temp,
            top_k,
            top_p,
            rep_penalty,
            &generated,
            &mut rng,
        )
        .unwrap();
        prop_assert!(idx < logits.len());
    }

    #[test]
    fn prop_tokenizer_encode_decode_non_empty(tokens_count in 1usize..=12) {
        let mut tok = Tokenizer::new();
        for i in 1..=tokens_count {
            tok.add_token(&format!("tok{i}"), i);
        }
        let text = (1..=tokens_count)
            .map(|i| format!("tok{i}"))
            .collect::<Vec<_>>()
            .join(" ");

        let ids = tok.encode(&text);
        prop_assert!(!ids.is_empty());
        let decoded = tok.decode(&ids);
        prop_assert!(!decoded.is_empty());
    }
}