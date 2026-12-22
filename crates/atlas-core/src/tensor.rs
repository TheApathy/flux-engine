// SPDX-License-Identifier: AGPL-3.0-only

use crate::dtype::DType;

/// A zero-copy reference to a GPU tensor backed by a raw CUDA device pointer.
///
/// Wraps caller-allocated device memory (`CUdeviceptr`) with shape, stride,
/// and element dtype metadata for kernel launches without taking ownership.
#[derive(Debug, Clone)]
pub struct TensorRef {
    /// Raw CUDA device pointer (`CUdeviceptr`)
    pub ptr: u64,

    /// Shape dimensions (e.g., [batch, seq_len, hidden_size])
    pub shape: Vec<usize>,

    /// Strides in elements (not bytes)
    pub strides: Vec<usize>,

    /// Element data type
    pub dtype: DType,
}

impl TensorRef {
    /// Fallible constructor returning `None` if contiguous stride computation overflows `usize`.
    #[must_use]
    pub fn try_new(ptr: u64, shape: Vec<usize>, dtype: DType) -> Option<Self> {
        let strides = Self::checked_contiguous_strides(&shape)?;
        Some(Self {
            ptr,
            shape,
            strides,
            dtype,
        })
    }

    /// Create a new tensor reference from a raw pointer and shape.
    /// Assumes contiguous (row-major) layout.
    ///
    /// # Panics
    /// Panics if contiguous stride computation overflows `usize`.
    pub fn new(ptr: u64, shape: Vec<usize>, dtype: DType) -> Self {
        Self::try_new(ptr, shape, dtype).expect("TensorRef::contiguous_strides overflowed usize")
    }

    /// Total number of elements, returning `None` if the shape product overflows `usize`.
    #[must_use]
    pub fn checked_numel(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }

    /// Total number of elements.
    ///
    /// # Panics
    /// Panics if the product of `self.shape` dimensions overflows `usize`.
    pub fn numel(&self) -> usize {
        self.checked_numel()
            .expect("TensorRef::numel overflowed usize")
    }

    /// Total size in bytes, returning `None` if element count or byte size overflows `usize`.
    #[must_use]
    pub fn checked_size_bytes(&self) -> Option<usize> {
        let numel = self.checked_numel()?;
        let elem_bits = self.dtype.element_size_bits();
        if elem_bits.is_multiple_of(8) {
            numel.checked_mul(elem_bits / 8)
        } else {
            let whole = (numel / 8).checked_mul(elem_bits)?;
            let rem = ((numel % 8) * elem_bits).div_ceil(8);
            whole.checked_add(rem)
        }
    }

    /// Total size in bytes.
    ///
    /// # Panics
    /// Panics if the element count or byte size overflows `usize`.
    pub fn size_bytes(&self) -> usize {
        self.checked_size_bytes()
            .expect("TensorRef::size_bytes overflowed usize")
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Compute contiguous (C-order / row-major) strides from shape, returning `None` on overflow.
    fn checked_contiguous_strides(shape: &[usize]) -> Option<Vec<usize>> {
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1].checked_mul(shape[i + 1])?;
        }
        Some(strides)
    }

    /// Raw pointer cast to a typed device pointer (for kernel launches).
    pub fn as_device_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }

    /// Mutable raw pointer cast.
    pub fn as_device_ptr_mut<T>(&self) -> *mut T {
        self.ptr as *mut T
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_numel_and_size_bytes_detect_overflow() {
        let t = TensorRef {
            ptr: 0,
            shape: vec![usize::MAX / 2, 4],
            strides: vec![4, 1],
            dtype: DType::BF16,
        };
        assert_eq!(t.checked_numel(), None);
        assert_eq!(t.checked_size_bytes(), None);

        let big_bf16 = TensorRef {
            ptr: 0,
            shape: vec![(usize::MAX / 2) + 1],
            strides: vec![1],
            dtype: DType::BF16,
        };
        assert_eq!(big_bf16.checked_numel(), Some((usize::MAX / 2) + 1));
        assert_eq!(big_bf16.checked_size_bytes(), None);
    }

    #[test]
    #[should_panic(expected = "contiguous_strides overflowed usize")]
    fn new_panics_on_stride_overflow() {
        let _ = TensorRef::new(0, vec![2, usize::MAX / 2, 4], DType::BF16);
    }

    #[test]
    fn try_new_returns_none_on_zero_element_stride_overflow() {
        assert!(TensorRef::try_new(0, vec![0, usize::MAX / 2, 4], DType::BF16).is_none());
        let ok = TensorRef::try_new(0, vec![2, 3, 4], DType::BF16).unwrap();
        assert_eq!(ok.strides, vec![12, 4, 1]);
    }
}
