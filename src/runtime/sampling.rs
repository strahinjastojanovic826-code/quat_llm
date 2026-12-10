use crate::core::error::{QuatError, Result};

pub struct FastRng {
    state: u64,
}

impl FastRng {
    pub fn from_seed(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };
        Self { state: s }
    }

    pub(crate) fn from_entropy_like() -> Self {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};

        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(0x517CC1B727220A95);
        Self::from_seed(hasher.finish())
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub(crate) fn next_f32(&mut self) -> f32 {
        let v = (self.next_u64() >> 40) as u32;
        (v as f32) / ((1u32 << 24) as f32)
    }
}

pub fn sample_with_rng(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    generated_tokens: &[usize],
    rng: &mut FastRng,
) -> Result<usize> {
    if logits.is_empty() {
        return Err(QuatError::InvalidPointer);
    }

    let mut logits_vec: Vec<f32> = logits.to_vec();

    // 1. Repetition penalty
    if repetition_penalty > 0.0 && (repetition_penalty - 1.0).abs() > f32::EPSILON {
        for &token in generated_tokens {
            if token < logits_vec.len() {
                if logits_vec[token] < 0.0 {
                    logits_vec[token] *= repetition_penalty;
                } else {
                    logits_vec[token] /= repetition_penalty;
                }
            }
        }
    }

    // 2. Temperature or greedy fallback
    if temperature <= 0.0 {
        let max_idx = logits_vec
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx)
            .ok_or(QuatError::InvalidPointer)?;
        return Ok(max_idx);
    }

    for logit in logits_vec.iter_mut() {
        *logit /= temperature;
    }

    // 3. Numerically stable softmax
    let max_val = logits_vec
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exp_sum = 0.0_f32;
    let mut probs: Vec<(usize, f32)> = logits_vec
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let p = (v - max_val).exp();
            exp_sum += p;
            (i, p)
        })
        .collect();

    if exp_sum > 0.0 && exp_sum.is_finite() {
        for (_, p) in probs.iter_mut() {
            *p /= exp_sum;
        }
    } else {
        let uniform = 1.0_f32 / (probs.len() as f32);
        for (_, p) in probs.iter_mut() {
            *p = uniform;
        }
    }

    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // 4. Top-K filtering
    if top_k > 0 && top_k < probs.len() {
        probs.truncate(top_k);
    }

    // 5. Top-P (nucleus) filtering
    if top_p > 0.0 && top_p < 1.0 && !probs.is_empty() {
        let mut cumulative_prob = 0.0_f32;
        let mut keep_len = 0usize;
        for (_, p) in probs.iter() {
            cumulative_prob += *p;
            keep_len += 1;
            if cumulative_prob >= top_p {
                break;
            }
        }
        probs.truncate(keep_len.max(1));
    }

    if probs.is_empty() {
        return Err(QuatError::InvalidPointer);
    }

    // 6. True stochastic sampling using RNG over filtered probabilities
    let sum_probs: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum_probs <= 0.0 || !sum_probs.is_finite() {
        return Ok(probs[0].0);
    }

    let mut target = rng.next_f32() * sum_probs;
    for &(idx, p) in &probs {
        if target <= p {
            return Ok(idx);
        }
        target -= p;
    }

    Ok(probs.last().map(|(idx, _)| *idx).unwrap_or(probs[0].0))
}

pub fn sample_advanced(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    generated_tokens: &[usize],
) -> Result<usize> {
    let mut rng = FastRng::from_entropy_like();
    sample_with_rng(
        logits,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        generated_tokens,
        &mut rng,
    )
}

pub fn sample(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Result<usize> {
    sample_advanced(logits, temperature, top_k, top_p, 1.0, &[])
}