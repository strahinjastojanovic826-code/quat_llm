use crate::core::error::{QuatError, Result};
use crate::network::kv_cache::KvCache;
use crate::quant::model::Bit2Linear;

#[derive(Debug, Clone)]
pub struct Bit2MultiHeadAttention {
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub q_proj: Bit2Linear,
    pub k_proj: Bit2Linear,
    pub v_proj: Bit2Linear,
    pub out_proj: Bit2Linear,
}

impl Bit2MultiHeadAttention {
    pub fn new(hidden_dim: usize, num_heads: usize) -> Self {
        let head_dim: usize = hidden_dim / num_heads;
        Self {
            hidden_dim,
            num_heads,
            head_dim,
            q_proj: Bit2Linear::new(hidden_dim, hidden_dim),
            k_proj: Bit2Linear::new(hidden_dim, hidden_dim),
            v_proj: Bit2Linear::new(hidden_dim, hidden_dim),
            out_proj: Bit2Linear::new(hidden_dim, hidden_dim),
        }
    }

    pub fn forward<C: KvCache + ?Sized>(
    &mut self,
    input: &[f32],
    output: &mut [f32],
    cache: &mut C,
    pos: usize,
) -> Result<()> {
    if input.len() != self.hidden_dim || output.len() != self.hidden_dim {
        return Err(QuatError::DimensionMismatch {
            expected: self.hidden_dim,
            got: input.len(),
        });
    }

    let mut q = vec![0.0f32; self.hidden_dim];
    let mut k = vec![0.0f32; self.hidden_dim];
    let mut v = vec![0.0f32; self.hidden_dim];

    self.q_proj.forward(input, &mut q)?;
    self.k_proj.forward(input, &mut k)?;
    self.v_proj.forward(input, &mut v)?;

    crate::core::ops::apply_rope(&mut q, pos, self.head_dim)?;
    crate::core::ops::apply_rope(&mut k, pos, self.head_dim)?;

    cache.append_kv(&k, &v, pos)?;

    let seq_len = cache.len();
    output.fill(0.0);

    const TILE_SIZE: usize = 16;
    let mut attn_out = vec![0.0f32; self.hidden_dim];
    let scale = 1.0f32 / (self.head_dim as f32).sqrt();

    for h in 0..self.num_heads {
        let h_off = h * self.head_dim;
        let q_chunk = &q[h_off..h_off + self.head_dim];

        for t_block in (0..seq_len).step_by(TILE_SIZE) {
            let block_end = std::cmp::min(t_block + TILE_SIZE, seq_len);
            let mut tile_scores = vec![0.0f32; block_end - t_block];

            for (local_idx, t) in (t_block..block_end).enumerate() {
                let k_vec = cache.get_k_at(t, self.hidden_dim)?;
                let k_chunk = &k_vec[h_off..h_off + self.head_dim];

                let dot_prod: f32 = q_chunk
                    .iter()
                    .zip(k_chunk.iter())
                    .map(|(a, b)| a * b)
                    .sum();

                tile_scores[local_idx] = dot_prod * scale;
            }

            crate::core::ops::softmax(&mut tile_scores)?;

            for (local_idx, t) in (t_block..block_end).enumerate() {
                let score = tile_scores[local_idx];
                let v_vec = cache.get_v_at(t, self.hidden_dim)?;
                let v_chunk = &v_vec[h_off..h_off + self.head_dim];

                for d in 0..self.head_dim {
                    attn_out[h_off + d] += score * v_chunk[d];
                }
            }
        }
    }

    self.out_proj.forward(&attn_out, output)?;
    Ok(())
}

    /// Creates a quaternary attention module with Grouped-Query / Multi-Query support.
    /// Set `num_kv_heads == num_heads` for standard MHA, `1` for MQA, or a divisor for GQA.
    pub fn new_gqa(
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
    ) -> Result<Self> {
        let kv_heads: usize = num_kv_heads.max(1);
        if num_heads == 0 || hidden_dim % num_heads != 0 || num_heads % kv_heads != 0 {
            return Err(QuatError::DimensionMismatch {
                expected: num_heads,
                got: kv_heads,
            });
        }

        let head_dim: usize = hidden_dim / num_heads;
        let kv_dim: usize = head_dim * kv_heads;
        Ok(Self {
            hidden_dim,
            num_heads,
            head_dim,
            q_proj: Bit2Linear::new(hidden_dim, hidden_dim),
            k_proj: Bit2Linear::new(hidden_dim, kv_dim),
            v_proj: Bit2Linear::new(hidden_dim, kv_dim),
            out_proj: Bit2Linear::new(hidden_dim, hidden_dim),
        })
    }

    /// Single-token forward pass with GQA/MQA head mapping, causal masking up to `pos`,
    /// and unified `KvCache` trait support.
    pub fn forward_gqa_causal<C: KvCache + ?Sized>(
        &self,
        input: &[f32],
        output: &mut [f32],
        cache: &mut C,
        pos: usize,
        num_kv_heads: usize,
    ) -> Result<()> {
        if input.len() != self.hidden_dim || output.len() != self.hidden_dim {
            return Err(QuatError::DimensionMismatch {
                expected: self.hidden_dim,
                got: input.len(),
            });
        }

        let kv_heads: usize = num_kv_heads.max(1);
        let kv_dim: usize = self.head_dim * kv_heads;
        let group_size: usize = (self.num_heads / kv_heads).max(1);

        let mut q: Vec<f32> = vec![0.0f32; self.hidden_dim];
        let mut k: Vec<f32> = vec![0.0f32; kv_dim];
        let mut v: Vec<f32> = vec![0.0f32; kv_dim];

        self.q_proj.forward(input, &mut q)?;
        self.k_proj.forward(input, &mut k)?;
        self.v_proj.forward(input, &mut v)?;

        crate::core::ops::apply_rope(&mut q, pos, self.head_dim)?;
        crate::core::ops::apply_rope(&mut k, pos, self.head_dim)?;

        cache.append_kv(&k, &v, pos)?;

        let active_len: usize = (cache.len()).min(pos + 1);
        output.fill(0.0);
        let mut attn_out: Vec<f32> = vec![0.0f32; self.hidden_dim];
        let scale: f32 = 1.0_f32 / (self.head_dim as f32).sqrt();

        for h in 0..self.num_heads {
            let h_off: usize = h * self.head_dim;
            let q_chunk: &[f32] = &q[h_off..h_off + self.head_dim];
            let kv_head_idx: usize = h / group_size;
            let kv_off: usize = kv_head_idx * self.head_dim;

            let mut scores: Vec<f32> = vec![f32::NEG_INFINITY; active_len];
            for (local_idx, t) in (0..active_len).enumerate() {
                if t > pos {
                    continue; // Causal mask: block future positions
                }
                let k_vec: Vec<f32> = cache.get_k_at(t, kv_dim)?;
                let k_chunk: &[f32] = &k_vec[kv_off..kv_off + self.head_dim];
                let dot_prod: f32 = q_chunk
                    .iter()
                    .zip(k_chunk.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                scores[local_idx] = dot_prod * scale;
            }

            crate::core::ops::softmax(&mut scores)?;

            for (local_idx, t) in (0..active_len).enumerate() {
                if t > pos {
                    continue;
                }
                let score: f32 = scores[local_idx];
                let v_vec: Vec<f32> = cache.get_v_at(t, kv_dim)?;
                let v_chunk: &[f32] = &v_vec[kv_off..kv_off + self.head_dim];
                for d in 0..self.head_dim {
                    attn_out[h_off + d] += score * v_chunk[d];
                }
            }
        }

        self.out_proj.forward(&attn_out, output)?;
        Ok(())
    }

    /// Batch / prefill forward pass over multiple tokens (`seq_len * hidden_dim`),
    /// applying causal masking (`k_pos <= q_pos`) and populating the KV cache.
    pub fn forward_prefill<C: KvCache + ?Sized>(
        &self,
        tokens_hidden: &[f32],
        seq_len: usize,
        output_hidden: &mut [f32],
        cache: &mut C,
        start_pos: usize,
        num_kv_heads: usize,
    ) -> Result<()> {
        if tokens_hidden.len() != seq_len * self.hidden_dim
            || output_hidden.len() != seq_len * self.hidden_dim
        {
            return Err(QuatError::DimensionMismatch {
                expected: seq_len * self.hidden_dim,
                got: tokens_hidden.len(),
            });
        }

        let kv_heads: usize = num_kv_heads.max(1);
        let kv_dim: usize = self.head_dim * kv_heads;
        let group_size: usize = (self.num_heads / kv_heads).max(1);
        let scale: f32 = 1.0_f32 / (self.head_dim as f32).sqrt();

        // 1. Project & RoPE all prompt tokens into KV cache
        let mut all_q: Vec<f32> = vec![0.0f32; seq_len * self.hidden_dim];
        for s in 0..seq_len {
            let pos: usize = start_pos + s;
            let in_slice: &[f32] = &tokens_hidden[s * self.hidden_dim..(s + 1) * self.hidden_dim];
            let q_slice: &mut [f32] = &mut all_q[s * self.hidden_dim..(s + 1) * self.hidden_dim];
            let mut k: Vec<f32> = vec![0.0f32; kv_dim];
            let mut v: Vec<f32> = vec![0.0f32; kv_dim];

            self.q_proj.forward(in_slice, q_slice)?;
            self.k_proj.forward(in_slice, &mut k)?;
            self.v_proj.forward(in_slice, &mut v)?;

            crate::core::ops::apply_rope(q_slice, pos, self.head_dim)?;
            crate::core::ops::apply_rope(&mut k, pos, self.head_dim)?;
            cache.append_kv(&k, &v, pos)?;
        }

        // 2. Causal attention per query token in the prefill chunk
        for s in 0..seq_len {
            let q_pos: usize = start_pos + s;
            let q_base: usize = s * self.hidden_dim;
            let mut attn_out: Vec<f32> = vec![0.0f32; self.hidden_dim];
            let visible_len: usize = (cache.len()).min(q_pos + 1);

            for h in 0..self.num_heads {
                let h_off: usize = h * self.head_dim;
                let q_chunk: &[f32] = &all_q[q_base + h_off..q_base + h_off + self.head_dim];
                let kv_head_idx: usize = h / group_size;
                let kv_off: usize = kv_head_idx * self.head_dim;

                let mut scores: Vec<f32> = vec![f32::NEG_INFINITY; visible_len];
                for t in 0..visible_len {
                    let k_vec: Vec<f32> = cache.get_k_at(t, kv_dim)?;
                    let k_chunk: &[f32] = &k_vec[kv_off..kv_off + self.head_dim];
                    let dot_prod: f32 = q_chunk
                        .iter()
                        .zip(k_chunk.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    scores[t] = dot_prod * scale;
                }

                crate::core::ops::softmax(&mut scores)?;

                for t in 0..visible_len {
                    let score: f32 = scores[t];
                    let v_vec: Vec<f32> = cache.get_v_at(t, kv_dim)?;
                    let v_chunk: &[f32] = &v_vec[kv_off..kv_off + self.head_dim];
                    for d in 0..self.head_dim {
                        attn_out[h_off + d] += score * v_chunk[d];
                    }
                }
            }

            let out_slice: &mut [f32] =
                &mut output_hidden[s * self.hidden_dim..(s + 1) * self.hidden_dim];
            self.out_proj.forward(&attn_out, out_slice)?;
        }

        Ok(())
    }
}