use crate::network::attention::Bit2MultiHeadAttention;
use crate::network::embedding::Embedding;
use crate::core::error::Result;
use crate::network::kv_cache::KvCache;
use crate::quant::model::{Bit2Linear, MixedPrecisionLayer};
use crate::core::ops::{rms_norm, silu};
use crate::core::error::QuatError;

#[derive(Debug, Clone)]
pub struct TransformerLayer {
    pub attention: Bit2MultiHeadAttention,
    pub ffn_gate: Bit2Linear,
    pub ffn_up: Bit2Linear,
    pub ffn_down: Bit2Linear,
}

impl TransformerLayer {
    pub fn new(hidden_dim: usize, num_heads: usize) -> Self {
        TransformerLayer {
            attention: Bit2MultiHeadAttention::new(hidden_dim, num_heads),
            ffn_gate: Bit2Linear::new(hidden_dim, hidden_dim * 2),
            ffn_up: Bit2Linear::new(hidden_dim, hidden_dim * 2),
            ffn_down: Bit2Linear::new(hidden_dim * 2, hidden_dim),
        }
    }

    pub fn run_ffn_block(
        &self,
        norm_buf: &[f32],
        ffn_out: &mut [f32],
        mixed_gate: Option<&MixedPrecisionLayer>,
        mixed_up: Option<&MixedPrecisionLayer>,
        mixed_down: Option<&MixedPrecisionLayer>,
    ) -> Result<()> {
        let hidden_dim = norm_buf.len();
        let ffn_dim = hidden_dim * 2;
        let mut gate = vec![0.0_f32; ffn_dim];
        let mut up = vec![0.0_f32; ffn_dim];

        match mixed_gate {
            Some(m) => m.forward_mixed(norm_buf, &mut gate)?,
            None => self.ffn_gate.forward(norm_buf, &mut gate)?,
        }

        match mixed_up {
            Some(m) => m.forward_mixed(norm_buf, &mut up)?,
            None => self.ffn_up.forward(norm_buf, &mut up)?,
        }

        let mut ffn_hidden = vec![0.0_f32; ffn_dim];
        for j in 0..gate.len() {
            ffn_hidden[j] = silu(gate[j]) * up[j];
        }

        match mixed_down {
            Some(m) => m.forward_mixed(&ffn_hidden, ffn_out)?,
            None => self.ffn_down.forward(&ffn_hidden, ffn_out)?,
        }

        Ok(())
    }

    /// Runs attention + residual with per-layer `attn_norm_weight` and unified `KvCache`.
    pub fn forward_attn_with_norm<C: KvCache + ?Sized>(
        &mut self,
        x: &mut [f32],
        norm_buf: &mut [f32],
        attn_norm_weight: &[f32],
        cache: &mut C,
        pos: usize,
        num_kv_heads: usize,
    ) -> Result<()> {
        rms_norm(x, attn_norm_weight, norm_buf, 1e-5)?;
        let mut attn_out = vec![0.0_f32; x.len()];
        self.attention
            .forward_gqa_causal(norm_buf, &mut attn_out, cache, pos, num_kv_heads)?;
        for j in 0..x.len() {
            x[j] += attn_out[j];
        }
        Ok(())
    }

    /// Runs SwiGLU FFN + residual with per-layer `ffn_norm_weight`.
    pub fn forward_ffn_with_norm(
        &self,
        x: &mut [f32],
        norm_buf: &mut [f32],
        ffn_norm_weight: &[f32],
    ) -> Result<()> {
        let hidden_dim = x.len();
        let ffn_dim = hidden_dim * 2;
        rms_norm(x, ffn_norm_weight, norm_buf, 1e-5)?;

        let mut gate = vec![0.0_f32; ffn_dim];
        let mut up = vec![0.0_f32; ffn_dim];
        self.ffn_gate.forward(norm_buf, &mut gate)?;
        self.ffn_up.forward(norm_buf, &mut up)?;

        let mut ffn_hidden = vec![0.0_f32; ffn_dim];
        for j in 0..ffn_dim {
            ffn_hidden[j] = silu(gate[j]) * up[j];
        }

        let mut ffn_out = vec![0.0_f32; hidden_dim];
        self.ffn_down.forward(&ffn_hidden, &mut ffn_out)?;
        for j in 0..hidden_dim {
            x[j] += ffn_out[j];
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Bit2Transformer {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub embedding: Embedding,
    pub layers: Vec<TransformerLayer>,
    pub lm_head: Bit2Linear,
    pub norm_weight: Vec<f32>,
}

impl Bit2Transformer {
    pub fn new(
        vocab_size: usize,
        hidden_dim: usize,
        num_layers: usize,
        num_heads: usize,
    ) -> Self {
        let layers = (0..num_layers)
            .map(|_| TransformerLayer::new(hidden_dim, num_heads))
            .collect();

        Bit2Transformer {
            hidden_dim,
            vocab_size,
            embedding: Embedding::new(vocab_size, hidden_dim),
            layers,
            lm_head: Bit2Linear::new(hidden_dim, vocab_size),
            norm_weight: vec![1.0f32; hidden_dim],
        }
    }

    pub fn forward<C: KvCache>(
    &mut self,
    token_id: usize,
    pos: usize,
    caches: &mut [C],
) -> Result<Vec<f32>> {
    if caches.len() < self.layers.len() {
        return Err(QuatError::DimensionMismatch {
            expected: self.layers.len(),
            got: caches.len(),
        });
    }

    let mut x = vec![0.0f32; self.hidden_dim];
    self.embedding.forward(token_id, &mut x)?;

    let mut norm_buf = vec![0.0f32; self.hidden_dim];
    for (i, layer) in self.layers.iter_mut().enumerate() {
        crate::core::ops::rms_norm(&x, &self.norm_weight, &mut norm_buf, 1e-5)?;
        let mut attn_out = vec![0.0f32; self.hidden_dim];
        layer.attention.forward(&norm_buf, &mut attn_out, &mut caches[i], pos)?;

        for j in 0..self.hidden_dim {
            x[j] += attn_out[j];
        }

        crate::core::ops::rms_norm(&x, &self.norm_weight, &mut norm_buf, 1e-5)?;
        let mut gate = vec![0.0f32; self.hidden_dim * 2];
        let mut up = vec![0.0f32; self.hidden_dim * 2];
        layer.ffn_gate.forward(&norm_buf, &mut gate)?;
        layer.ffn_up.forward(&norm_buf, &mut up)?;

        let mut ffn_hidden = vec![0.0f32; self.hidden_dim * 2];
        for j in 0..gate.len() {
            ffn_hidden[j] = crate::core::ops::silu(gate[j]) * up[j];
        }

        let mut ffn_out = vec![0.0f32; self.hidden_dim];
        layer.ffn_down.forward(&ffn_hidden, &mut ffn_out)?;

        for j in 0..self.hidden_dim {
            x[j] += ffn_out[j];
        }
    }

    crate::core::ops::rms_norm(&x, &self.norm_weight, &mut norm_buf, 1e-5)?;
    let mut logits = vec![0.0f32; self.vocab_size];
    self.lm_head.forward(&norm_buf, &mut logits)?;
    crate::core::ops::softmax(&mut logits)?;

    Ok(logits)
}

    pub fn load_weights_from_bytes(&mut self, buffer: &[u8]) -> Result<()> {
    let f32_count = buffer.len() / std::mem::size_of::<f32>();
    if buffer.len() % std::mem::size_of::<f32>() != 0 {
        return Err(QuatError::DimensionMismatch {
            expected: f32_count * std::mem::size_of::<f32>(),
            got: buffer.len(),
        });
    }

    let emb_len = self.vocab_size * self.hidden_dim;
    let ffn_2x_len = self.hidden_dim * (self.hidden_dim * 2);
    let ffn_down_len = (self.hidden_dim * 2) * self.hidden_dim;
    let per_layer_len = ffn_2x_len * 2 + ffn_down_len;
    let lm_head_len = self.hidden_dim * self.vocab_size;
    let expected_f32s = emb_len + self.layers.len() * per_layer_len + lm_head_len;

    if f32_count < expected_f32s {
        return Err(QuatError::DimensionMismatch {
            expected: expected_f32s,
            got: f32_count,
        });
    }

    let mut weights = Vec::with_capacity(f32_count);
    for chunk in buffer.chunks_exact(4) {
        weights.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let mut cursor = 0;

    // 1. Embeddings
    self.embedding
        .weights
        .copy_from_slice(&weights[cursor..cursor + emb_len]);
    cursor += emb_len;

    // 2. Transformer layers quantized to 2-bit quaternary values (00, 01, 10, 11)
    for layer in &mut self.layers {
        load_2bit_linear_weights(
            &mut layer.ffn_gate,
            &weights[cursor..cursor + ffn_2x_len],
        )?;
        cursor += ffn_2x_len;

        load_2bit_linear_weights(
            &mut layer.ffn_up,
            &weights[cursor..cursor + ffn_2x_len],
        )?;
        cursor += ffn_2x_len;

        load_2bit_linear_weights(
            &mut layer.ffn_down,
            &weights[cursor..cursor + ffn_down_len],
        )?;
        cursor += ffn_down_len;
    }

    // 3. LM head quantized to 2-bit quaternary values
    load_2bit_linear_weights(&mut self.lm_head, &weights[cursor..cursor + lm_head_len])?;

    Ok(())
}

    /// Prefills multiple prompt tokens at once using per-layer norms, causal GQA/MQA,
    /// and a dedicated final RMSNorm before `lm_head`.
    pub fn prefill_and_logits<C: KvCache>(
        &mut self,
        prompt_tokens: &[usize],
        caches: &mut [C],
        start_pos: usize,
        num_kv_heads: usize,
        attn_norms: &[Vec<f32>],
        ffn_norms: &[Vec<f32>],
        final_norm: &[f32],
    ) -> Result<Vec<f32>> {
        if caches.len() != self.layers.len() {
            return Err(QuatError::DimensionMismatch {
                expected: self.layers.len(),
                got: caches.len(),
            });
        }

        let seq_len = prompt_tokens.len();
        if seq_len == 0 {
            return Err(QuatError::InvalidPointer);
        }

        let mut hidden_states = vec![0.0_f32; seq_len * self.hidden_dim];
        for (s, &tok_id) in prompt_tokens.iter().enumerate() {
            let out_slice = &mut hidden_states[s * self.hidden_dim..(s + 1) * self.hidden_dim];
            self.embedding.forward(tok_id, out_slice)?;
        }

        let mut norm_buf = vec![0.0_f32; self.hidden_dim];
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let a_norm = attn_norms
                .get(layer_idx)
                .map(|v| v.as_slice())
                .unwrap_or(&self.norm_weight);
            let f_norm = ffn_norms
                .get(layer_idx)
                .map(|v| v.as_slice())
                .unwrap_or(&self.norm_weight);

            for s in 0..seq_len {
                let pos = start_pos + s;
                let x_slice = &mut hidden_states[s * self.hidden_dim..(s + 1) * self.hidden_dim];
                layer.forward_attn_with_norm(
                    x_slice,
                    &mut norm_buf,
                    a_norm,
                    &mut caches[layer_idx],
                    pos,
                    num_kv_heads,
                )?;
                layer.forward_ffn_with_norm(x_slice, &mut norm_buf, f_norm)?;
            }
        }

        // Apply dedicated final RMSNorm on the last token representation before lm_head
        let last_hidden = &hidden_states[(seq_len - 1) * self.hidden_dim..seq_len * self.hidden_dim];
        rms_norm(last_hidden, final_norm, &mut norm_buf, 1e-5)?;

        let mut logits = vec![0.0_f32; self.vocab_size];
        self.lm_head.forward(&norm_buf, &mut logits)?;
        Ok(logits)
    }
}

fn load_2bit_linear_weights(
    linear: &mut crate::quant::model::Bit2Linear,
    src: &[f32],
) -> Result<()> {
    let expected = linear.out_features * linear.in_features;
    if src.len() != expected {
        return Err(QuatError::DimensionMismatch {
            expected,
            got: src.len(),
        });
    }

    for row in 0..linear.out_features {
        let start = row * linear.in_features;
        let end = start + linear.in_features;
        linear.weights[row] = crate::quant::array::Bit2Array::from_f32_slice(&src[start..end]);
    }

    Ok(())
}