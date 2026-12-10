// examples/quaternary_quant.rs
// Practical example of 2-bit quaternary quantization (00, 01, 10, 11),
// 75% memory savings vs f32, block quantization, and dot products.

use quat_llm::quant::array::{Bit2Array, BlockQuantizedArray, QuantizedActivations};
use quat_llm::quant::bit2::Bit2Val;

fn main() {
    let weights: Vec<f32> = vec![
        -0.92, -0.31, 0.28, 0.85,
        -0.75, -0.10, 0.40, 0.95,
        -0.50,  0.05, 0.15, -0.80,
         0.60, -0.45, 0.70, -0.20,
    ];
    let activations: Vec<f32> = vec![
        0.50, -0.25, 0.75, -0.50,
        0.20,  0.60, -0.30, 0.10,
       -0.40,  0.80, -0.15, 0.35,
        0.10, -0.70,  0.45, 0.25,
    ];

    let f32_bytes = std::mem::size_of_val(weights.as_slice());
    let bit2_arr = Bit2Array::from_f32_slice(&weights);
    let bit2_bytes = bit2_arr.data.len() + std::mem::size_of::<f32>();
    let savings_pct = (1.0 - (bit2_bytes as f64 / f32_bytes as f64)) * 100.0;

    println!("=== Quaternary (2-bit: 00, 01, 10, 11) Quantization Example ===");
    println!("Elements count: {}", weights.len());
    println!("Original f32 weight bytes: {} B", f32_bytes);
    println!("Packed 2-bit array payload bytes: {} B (scale: {:.4})", bit2_arr.data.len(), bit2_arr.scale);
    println!("Approximate memory savings: {:.1}%", savings_pct);

    println!("\n--- Sample 2-bit Encodings ---");
    for i in 0..weights.len().min(6) {
        let q = bit2_arr.get(i).unwrap_or(Bit2Val::Val00);
        println!(
            "idx={:2} | orig={:+.3} | 2bit={:02b} | dequant={:+.4}",
            i,
            weights[i],
            q as u8,
            q.to_f32() * bit2_arr.scale
        );
    }

    let dot_bit2 = bit2_arr.dot_f32(&activations).expect("Bit2Array dot_f32 failed");
    let dot_ref: f32 = weights
        .iter()
        .zip(activations.iter())
        .map(|(w, a)| w * a)
        .sum();

    let block_size = 4;
    let clip_ratio = 0.05;
    let bq = BlockQuantizedArray::from_f32_slice_calibrated(&weights, block_size, clip_ratio);
    let dot_block = bq.dot(&activations).expect("BlockQuantizedArray dot failed");

    let q_act = QuantizedActivations::from_f32_slice(&activations, block_size, clip_ratio);
    let dot_q_act = bq
        .dot_quantized_activations(&q_act)
        .expect("dot_quantized_activations failed");

    println!("\n--- Dot Product Comparison ---");
    println!("Reference f32 dot product:              {:.6}", dot_ref);
    println!("Bit2Array (2-bit) dot product:          {:.6}", dot_bit2);
    println!("BlockQuantizedArray (bs={}) dot:       {:.6}", block_size, dot_block);
    println!("QuantizedActivations (2-bit x 2-bit):   {:.6}", dot_q_act);
}