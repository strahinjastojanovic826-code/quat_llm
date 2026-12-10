use crate::core::error::{QuatError, Result};

pub trait KvCache {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn reset(&mut self);

    fn append_kv(&mut self, k_data: &[f32], v_data: &[f32], pos: usize) -> Result<()>;

    fn get_k_at(&self, t: usize, hidden_or_kv_dim: usize) -> Result<Vec<f32>>;

    fn get_v_at(&self, t: usize, hidden_or_kv_dim: usize) -> Result<Vec<f32>>;
}

impl KvCache for KVCache {
    fn len(&self) -> usize {
        self.k.len()
    }

    fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
    }

    fn append_kv(&mut self, k_data: &[f32], v_data: &[f32], pos: usize) -> Result<()> {
        if pos < self.k.len() {
            self.k[pos] = k_data.to_vec();
            self.v[pos] = v_data.to_vec();
        } else {
            self.k.push(k_data.to_vec());
            self.v.push(v_data.to_vec());
        }
        Ok(())
    }

    fn get_k_at(&self, t: usize, _dim: usize) -> Result<Vec<f32>> {
        self.k
            .get(t)
            .cloned()
            .ok_or(QuatError::DimensionMismatch {
                expected: self.k.len(),
                got: t,
            })
    }

    fn get_v_at(&self, t: usize, _dim: usize) -> Result<Vec<f32>> {
        self.v
            .get(t)
            .cloned()
            .ok_or(QuatError::DimensionMismatch {
                expected: self.v.len(),
                got: t,
            })
    }
}

impl KvCache for StaticKVCache {
    fn len(&self) -> usize {
        self.current_len
    }

    fn reset(&mut self) {
        self.current_len = 0;
    }

    fn append_kv(&mut self, k_data: &[f32], v_data: &[f32], pos: usize) -> Result<()> {
        self.append(k_data, v_data, pos)
    }

    fn get_k_at(&self, t: usize, dim: usize) -> Result<Vec<f32>> {
        if t >= self.current_len {
            return Err(QuatError::DimensionMismatch {
                expected: self.current_len,
                got: t,
            });
        }
        let start: usize = t * dim;
        let end: usize = start + dim;
        if end > self.k_cache.len() {
            return Err(QuatError::DimensionMismatch {
                expected: self.k_cache.len(),
                got: end,
            });
        }
        Ok(self.k_cache[start..end].to_vec())
    }

    fn get_v_at(&self, t: usize, dim: usize) -> Result<Vec<f32>> {
        if t >= self.current_len {
            return Err(QuatError::DimensionMismatch {
                expected: self.current_len,
                got: t,
            });
        }
        let start: usize = t * dim;
        let end: usize = start + dim;
        if end > self.v_cache.len() {
            return Err(QuatError::DimensionMismatch {
                expected: self.v_cache.len(),
                got: end,
            });
        }
        Ok(self.v_cache[start..end].to_vec())
    }
}

impl KvCache for EfficientKVCache {
    fn len(&self) -> usize {
        self.current_len
    }

    fn reset(&mut self) {
        self.current_len = 0;
    }

    fn append_kv(&mut self, k_data: &[f32], v_data: &[f32], pos: usize) -> Result<()> {
        self.append(k_data, v_data, pos)
    }

    fn get_k_at(&self, t: usize, dim: usize) -> Result<Vec<f32>> {
        if t >= self.current_len {
            return Err(QuatError::DimensionMismatch {
                expected: self.current_len,
                got: t,
            });
        }
        let start: usize = t * dim;
        let end: usize = start + dim;
        if end > self.k_buffer.len() {
            return Err(QuatError::DimensionMismatch {
                expected: self.k_buffer.len(),
                got: end,
            });
        }
        Ok(self.k_buffer[start..end].to_vec())
    }

    fn get_v_at(&self, t: usize, dim: usize) -> Result<Vec<f32>> {
        if t >= self.current_len {
            return Err(QuatError::DimensionMismatch {
                expected: self.current_len,
                got: t,
            });
        }
        let start: usize = t * dim;
        let end: usize = start + dim;
        if end > self.v_buffer.len() {
            return Err(QuatError::DimensionMismatch {
                expected: self.v_buffer.len(),
                got: end,
            });
        }
        Ok(self.v_buffer[start..end].to_vec())
    }
}

#[derive(Debug, Clone)]
pub struct KVCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl KVCache {
    pub fn new() -> Self {
        KVCache {
            k: Vec::new(),
            v: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct StaticKVCache {
    pub k_cache: Vec<f32>, // Flat contiguous buffer: [max_seq_len, num_heads, head_dim]
    pub v_cache: Vec<f32>,
    pub max_seq_len: usize,
    pub hidden_dim: usize,
    pub current_len: usize,
}

impl StaticKVCache {
    pub fn new(max_seq_len: usize, hidden_dim: usize) -> Self {
        Self {
            k_cache: vec![0.0; max_seq_len * hidden_dim],
            v_cache: vec![0.0; max_seq_len * hidden_dim],
            max_seq_len,
            hidden_dim,
            current_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.current_len = 0;
    }

    pub fn append(&mut self, k_data: &[f32], v_data: &[f32], pos: usize) -> Result<()> {
        if pos >= self.max_seq_len {
            return Err(QuatError::DimensionMismatch {
                expected: self.max_seq_len,
                got: pos,
            });
        }
        let start_idx: usize = pos * self.hidden_dim;
        let end_idx: usize = start_idx + self.hidden_dim;

        self.k_cache[start_idx..end_idx].copy_from_slice(k_data);
        self.v_cache[start_idx..end_idx].copy_from_slice(v_data);
        self.current_len = self.current_len.max(pos + 1);
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct EfficientKVCache {
    pub k_buffer: Vec<f32>, // Flat contiguous memory block
    pub v_buffer: Vec<f32>, // Flat contiguous memory block
    pub max_seq_len: usize,
    pub hidden_dim: usize,
    pub current_len: usize,
}

impl EfficientKVCache {
    pub fn new(max_seq_len: usize, hidden_dim: usize) -> Self {
        Self {
            k_buffer: vec![0.0; max_seq_len * hidden_dim],
            v_buffer: vec![0.0; max_seq_len * hidden_dim],
            max_seq_len,
            hidden_dim,
            current_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.current_len = 0;
    }

    /// Appends new key-value data into pre-allocated memory without reallocations
    pub fn append(&mut self, k_data: &[f32], v_data: &[f32], pos: usize) -> Result<()> {
        if pos >= self.max_seq_len {
            return Err(QuatError::DimensionMismatch {
                expected: self.max_seq_len,
                got: pos,
            });
        }

        let start_idx: usize = pos * self.hidden_dim;
        let end_idx: usize = start_idx + self.hidden_dim;

        self.k_buffer[start_idx..end_idx].copy_from_slice(k_data);
        self.v_buffer[start_idx..end_idx].copy_from_slice(v_data);
        self.current_len = std::cmp::max(self.current_len, pos + 1);
        Ok(())
    }

    #[inline(always)]
    pub fn get_k(&self, pos: usize) -> &[f32] {
        let start: usize = pos * self.hidden_dim;
        &self.k_buffer[start..start + self.hidden_dim]
    }

    #[inline(always)]
    pub fn get_v(&self, pos: usize) -> &[f32] {
        let start: usize = pos * self.hidden_dim;
        &self.v_buffer[start..start + self.hidden_dim]
    }
}