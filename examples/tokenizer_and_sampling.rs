// examples/tokenizer_and_sampling.rs
// Practical example of Tokenizer encoding/decoding and stochastic sampling
// with temperature, top-k, top-p, and repetition penalty.

use quat_llm::runtime::generate::GenerationConfig;
use quat_llm::runtime::sampling::{sample_with_rng, FastRng};
use quat_llm::runtime::tokenizer::Tokenizer;

fn main() {
    println!("=== Tokenizer & Sampling Example ===");

    let mut tokenizer = Tokenizer::new();
    tokenizer.set_special_tokens(0, Some(1), Some(2));
    tokenizer.add_token("hello", 3);
    tokenizer.add_token("quat", 4);
    tokenizer.add_token("llm", 5);
    tokenizer.add_token("!", 6);

    let prompt = "hello quat llm!";
    let encoded = tokenizer.encode(prompt);
    let decoded = tokenizer.decode(&encoded);

    println!("\n--- Tokenizer ---");
    println!("Vocabulary size: {}", tokenizer.vocab_size());
    println!("Prompt text:     \"{}\"", prompt);
    println!("Encoded IDs:     {:?}", encoded);
    println!("Decoded text:    \"{}\"", decoded);

    let config = GenerationConfig {
        max_new_tokens: 6,
        temperature: 0.8,
        top_k: 3,
        top_p: 0.9,
        repetition_penalty: 1.15,
        ..GenerationConfig::default()
    };

    let logits = vec![0.1_f32, 0.2, 0.0, 2.4, 3.1, 2.8, 1.5];
    let mut rng = FastRng::from_seed(42);
    let mut generated_tokens = vec![4_usize]; // penalize repeating token 4 ("quat")

    println!("\n--- Sampling ---");
    println!("Config: temp={:.2}, top_k={}, top_p={:.2}, rep_penalty={:.2}",
        config.temperature, config.top_k, config.top_p, config.repetition_penalty);
    println!("Logits: {:?}", logits);

    for step in 0..5 {
        let next_id = sample_with_rng(
            &logits,
            config.temperature,
            config.top_k,
            config.top_p,
            config.repetition_penalty,
            &generated_tokens,
            &mut rng,
        )
        .expect("sample_with_rng failed");

        let token_str = tokenizer
            .inv_vocab
            .get(&next_id)
            .cloned()
            .unwrap_or_else(|| "<UNK>".to_string());

        println!(
            "Sample step={}: chosen_id={} (\"{}\") | prior_generated={:?}",
            step, next_id, token_str, generated_tokens
        );
        generated_tokens.push(next_id);
    }
}