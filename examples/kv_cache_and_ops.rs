// examples/kv_cache_and_ops.rs
// Practical example of core transformer math ops (softmax, rms_norm, silu, apply_rope)
// and unified KvCache usage across KVCache, StaticKVCache, and EfficientKVCache.

use quat_llm::core::ops::{apply_rope, rms_norm, silu, softmax};
use quat_llm::network::kv_cache::{EfficientKVCache, KVCache, KvCache, StaticKVCache};

fn main() {
    println!("=== Core Ops & Unified KvCache Example ===");

    let mut logits = vec![1.2_f32, 2.5, -0.3, 0.7];
    println!("\n--- Softmax ---");
    println!("Input logits: {:?}", logits);
    softmax(&mut logits).expect("softmax failed");
    let prob_sum: f32 = logits.iter().sum();
    println!("Probabilities: {:?} (sum={:.6})", logits, prob_sum);

    let x = vec![1.0_f32, -2.0, 3.0, -4.0];
    let norm_w = vec![1.0_f32; 4];
    let mut normed = vec![0.0_f32; 4];
    rms_norm(&x, &norm_w, &mut normed, 1e-5).expect("rms_norm failed");
    println!("\n--- RMSNorm & SiLU ---");
    println!("Input x:      {:?}", x);
    println!("RMSNorm out:  {:?}", normed);
    let silu_vals: Vec<f32> = x.iter().map(|&v| silu(v)).collect();
    println!("SiLU(x):      {:?}", silu_vals);

    let head_dim = 4;
    let pos = 3;
    let mut rope_vec = vec![1.0_f32, 0.5, -0.5, 2.0];
    apply_rope(&mut rope_vec, pos, head_dim).expect("apply_rope failed");
    println!("\n--- RoPE ---");
    println!("RoPE rotated vector at pos={}: {:?}", pos, rope_vec);

    let dim = 4;
    let max_seq = 8;
    let mut dyn_cache = KVCache::new();
    let mut static_cache = StaticKVCache::new(max_seq, dim);
    let mut eff_cache = EfficientKVCache::new(max_seq, dim);

    println!("\n--- KvCache Appending & Retrieval ---");
    for step in 0..3 {
        let k: Vec<f32> = (0..dim).map(|d| (step * 10 + d) as f32 * 0.1).collect();
        let v: Vec<f32> = (0..dim).map(|d| -((step * 10 + d) as f32 * 0.1)).collect();

        dyn_cache.append_kv(&k, &v, step).expect("dyn_cache append_kv failed");
        static_cache.append_kv(&k, &v, step).expect("static_cache append_kv failed");
        eff_cache.append_kv(&k, &v, step).expect("eff_cache append_kv failed");

        println!("Appended step={}: k={:?}, v={:?}", step, k, v);
    }

    println!(
        "Cache lengths -> dynamic={}, static={}, efficient={}",
        dyn_cache.len(),
        static_cache.len(),
        eff_cache.len()
    );
    println!(
        "K at t=1 -> dynamic={:?}, static={:?}, efficient={:?}",
        dyn_cache.get_k_at(1, dim).unwrap(),
        static_cache.get_k_at(1, dim).unwrap(),
        eff_cache.get_k_at(1, dim).unwrap()
    );
}