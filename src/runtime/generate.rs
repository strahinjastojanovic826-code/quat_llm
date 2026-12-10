use tokio::sync::mpsc;
use crate::core::error::{QuatError, Result};
use crate::network::kv_cache::{KvCache, KVCache};
use crate::runtime::sampling::{sample_with_rng, FastRng};
use crate::network::transformer::Bit2Transformer;

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub max_seq_len: Option<usize>,
    pub min_new_tokens: usize,
    pub eos_token_id: Option<usize>,
    pub stop_tokens: Vec<usize>,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            max_seq_len: None,
            min_new_tokens: 0,
            eos_token_id: None,
            stop_tokens: Vec::new(),
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.1,
        }
    }
}

pub fn should_stop(
    token_id: usize,
    generated_count: usize,
    config: &GenerationConfig,
) -> bool {
    if generated_count < config.min_new_tokens {
        return false;
    }
    if Some(token_id) == config.eos_token_id {
        return true;
    }
    config.stop_tokens.contains(&token_id)
}

impl Bit2Transformer {
    pub async fn generate_stream<C: KvCache>(
    &mut self,
    prompt_tokens: &[usize],
    max_new_tokens: usize,
    cache: &mut C,
    tx: mpsc::Sender<usize>,
) -> Result<()> {
    let config = GenerationConfig {
        max_new_tokens,
        ..GenerationConfig::default()
    };

    let mut tokens = prompt_tokens.to_vec();
    let mut current_pos = 0usize;
    let mut rng = FastRng::from_entropy_like();

    // Warm up KV cache with prompt tokens except the last one.
    for &token_id in prompt_tokens.iter().take(prompt_tokens.len().saturating_sub(1)) {
        if let Some(max_len) = config.max_seq_len {
            if current_pos >= max_len {
                break;
            }
        }
        let _ = self.forward(token_id, current_pos, std::slice::from_mut(cache))?;
        current_pos += 1;
    }

    let mut last_token = *tokens.last().ok_or(QuatError::InvalidPointer)?;
    let mut generated_count = 0usize;

    for _ in 0..config.max_new_tokens {
        if let Some(max_len) = config.max_seq_len {
            if current_pos >= max_len {
                break;
            }
        }

        let logits = self.forward(last_token, current_pos, std::slice::from_mut(cache))?;
        let next_token = sample_with_rng(
            &logits,
            config.temperature,
            config.top_k,
            config.top_p,
            config.repetition_penalty,
            &tokens,
            &mut rng,
        )?;

        if tx.send(next_token).await.is_err() {
            break;
        }

        tokens.push(next_token);
        generated_count += 1;
        last_token = next_token;
        current_pos += 1;

        if should_stop(next_token, generated_count, &config) {
            break;
        }
    }

    Ok(())
}

    pub fn generate(
    &mut self,
    prompt_tokens: &[usize],
    max_new_tokens: usize,
    caches: &mut [KVCache],
) -> Result<Vec<usize>> {
    let mut tokens = prompt_tokens.to_vec();
    let mut current_pos = 0;

    // Warm up KV cache with prompt tokens
    for &token_id in prompt_tokens.iter().take(prompt_tokens.len().saturating_sub(1)) {
        let _ = self.forward(token_id, current_pos, caches)?;
        current_pos += 1;
    }

    let mut last_token = *tokens.last().ok_or(QuatError::InvalidPointer)?;

    // Autoregressive generation loop
    for _ in 0..max_new_tokens {
        let logits = self.forward(last_token, current_pos, caches)?;

        let next_token = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx)
            .ok_or(QuatError::InvalidPointer)?;

        tokens.push(next_token);
        last_token = next_token;
        current_pos += 1;
    }

    Ok(tokens)
}

    pub fn generate_with_config(
        &mut self,
        prompt_tokens: &[usize],
        cache: &mut KVCache,
        config: &GenerationConfig,
    ) -> Result<Vec<usize>> {
        let mut tokens: Vec<usize> = prompt_tokens.to_vec();
        let mut current_pos: usize = 0;
        let mut rng = FastRng::from_entropy_like();

        for &token_id in prompt_tokens.iter().take(prompt_tokens.len().saturating_sub(1)) {
            if let Some(max_len) = config.max_seq_len {
                if current_pos >= max_len {
                    break;
                }
            }
            let _ = self.forward(token_id, current_pos, std::slice::from_mut(cache))?;
            current_pos += 1;
        }

        let mut last_token: usize = *tokens.last().ok_or(QuatError::InvalidPointer)?;
        let mut generated_count = 0usize;

        for _ in 0..config.max_new_tokens {
            if let Some(max_len) = config.max_seq_len {
                if current_pos >= max_len {
                    break;
                }
            }

            let logits: Vec<f32> = self.forward(last_token, current_pos, std::slice::from_mut(cache))?;
            let next_token = sample_with_rng(
                &logits,
                config.temperature,
                config.top_k,
                config.top_p,
                config.repetition_penalty,
                &tokens,
                &mut rng,
            )?;

            tokens.push(next_token);
            generated_count += 1;
            last_token = next_token;
            current_pos += 1;

            if should_stop(next_token, generated_count, config) {
                break;
            }
        }

        Ok(tokens)
    }

    pub async fn generate_stream_with_config<C: KvCache>(
        &mut self,
        prompt_tokens: &[usize],
        max_new_tokens: usize,
        cache: &mut C,
        tx: mpsc::Sender<usize>,
        eos_token_id: Option<usize>,
        stop_tokens: &[usize],
        max_seq_len: Option<usize>,
    ) -> Result<()> {
        let config = GenerationConfig {
            max_new_tokens,
            max_seq_len,
            min_new_tokens: 0,
            eos_token_id,
            stop_tokens: stop_tokens.to_vec(),
            ..GenerationConfig::default()
        };

        let mut tokens: Vec<usize> = prompt_tokens.to_vec();
        let mut current_pos: usize = 0;
        let mut rng = FastRng::from_entropy_like();

        for &token_id in prompt_tokens.iter().take(prompt_tokens.len().saturating_sub(1)) {
            if let Some(max_len) = config.max_seq_len {
                if current_pos >= max_len {
                    break;
                }
            }
            let _ = self.forward(token_id, current_pos, std::slice::from_mut(cache))?;
            current_pos += 1;
        }

        let mut last_token: usize = *tokens.last().ok_or(QuatError::InvalidPointer)?;
        let mut generated_count = 0usize;

        for _ in 0..config.max_new_tokens {
            if let Some(max_len) = config.max_seq_len {
                if current_pos >= max_len {
                    break;
                }
            }

            let logits: Vec<f32> = self.forward(last_token, current_pos, std::slice::from_mut(cache))?;
            let next_token = sample_with_rng(
                &logits,
                config.temperature,
                config.top_k,
                config.top_p,
                config.repetition_penalty,
                &tokens,
                &mut rng,
            )?;

            if tx.send(next_token).await.is_err() {
                break;
            }

            tokens.push(next_token);
            generated_count += 1;
            last_token = next_token;
            current_pos += 1;

            if should_stop(next_token, generated_count, &config) {
                break;
            }
        }

        Ok(())
    }
}