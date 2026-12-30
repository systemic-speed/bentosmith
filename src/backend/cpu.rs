//! CPU Backends: this is bentosmith's implementation of a row major flat cpu vector acting as the tensor.
//! contains: [CPUBackend], [CPUTensor]
use super::{Backend, Scalar, Ten};

/// CPU Tensor: a flat, row major vector that the CPU backend uses to sumulate an actual vector
///
/// NOTE: currently, only 2D operations are supported (transpose flips, and you only have axis 0 and axis 1)
#[derive(Debug, Clone)]
pub struct CPUTensor<T> {
    /// data of the tensor
    pub data: Vec<T>,
    /// shape of the tensor
    pub shape: Vec<usize>,
}

/// CPU Backend: a simple Backend that uses [CPUTensor] to do calculations
#[derive(Clone)]
pub struct CPUBackend;
// IMPLEMENTAIONS
impl Backend for CPUBackend {
    type Tensor<T: Scalar> = CPUTensor<T>;

    fn zeros<T: Scalar>(shape: &[usize]) -> Ten<Self, T> {
        CPUTensor {
            data: vec![T::zero(); shape.iter().product()],
            shape: shape.to_vec(),
        }
    }

    fn reshape<T: Scalar>(shape: &[usize], tensor: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(
            Self::num_elements(tensor) == shape.iter().product::<usize>(),
            "To reshape a tensor, you need to make the shape imply that it has the same number of elements as the tensor, but the tensor has {:?} elements, while the shape implies that the tensor should have {:?} elements",
            Self::num_elements(tensor),
            shape.iter().product::<usize>()
        );
        CPUTensor {
            data: tensor.data.clone(),
            shape: shape.to_vec(),
        }
    }

    fn add<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        Self::broadcast_binop(a, b, |a, b| a + b)
    }

    fn multiply<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        Self::broadcast_binop(a, b, |a, b| a * b)
    }

    fn divide<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        Self::broadcast_binop(a, b, |a, b| a / b)
    }

    fn exp<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        CPUTensor {
            data: a.data.iter().map(|&x| x.exp()).collect(),
            shape: a.shape.clone(),
        }
    }

    fn from_vec<T: Scalar>(shape: &[usize], data: &[T]) -> Ten<Self, T> {
        CPUTensor {
            data: data.to_vec(),
            shape: shape.to_vec(),
        }
    }

    fn to_vec<T: Scalar>(tensor: &Ten<Self, T>) -> Vec<T> {
        tensor.data.clone()
    }

    fn neg<T: Scalar + std::ops::Neg<Output = T>>(a: &Ten<Self, T>) -> Ten<Self, T> {
        CPUTensor {
            data: a.data.iter().map(|&x| -x).collect(),
            shape: a.shape.clone(),
        }
    }

    fn shape<T: Scalar>(a: &Ten<Self, T>) -> &[usize] {
        &a.shape
    }

    fn matmul<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        let (a_rank, b_rank) = (a.shape.len(), b.shape.len());

        let (m, k) = (a.shape[a_rank - 2], a.shape[a_rank - 1]);
        let (k2, n) = (b.shape[b_rank - 2], b.shape[b_rank - 1]);

        assert_eq!(
            k, k2,
            "matmul needs the first tensor's columns to equal the second one's rows, but a got {} while b got {}",
            k, k2
        );

        let b_t = Self::transpose(b);

        let a_mats = CPUTensor {
            data: a.data.chunks_exact(m * k).collect(),
            shape: a.shape[..a_rank - 2].to_vec(),
        };

        let b_mats = CPUTensor {
            data: b_t.data.chunks_exact(n * k).collect(),
            shape: b_t.shape[..b_rank - 2].to_vec(),
        };

        let res: CPUTensor<Vec<T>> =
            Self::broadcast_binop(&a_mats, &b_mats, |a_mat: &[T], b_mat: &[T]| {
                let mut c = Vec::with_capacity(m * n);

                for a_row in a_mat.chunks_exact(k) {
                    for b_row in b_mat.chunks_exact(k) {
                        c.push(
                            a_row
                                .iter()
                                .zip(b_row.iter())
                                .fold(T::zero(), |acc, (&x, &y)| acc + x * y),
                        );
                    }
                }
                c
            });

        let mut out_shape = res.shape;
        out_shape.extend_from_slice(&[m, n]);

        CPUTensor {
            data: res.data.into_iter().flatten().collect(),
            shape: out_shape,
        }
    }

    fn transpose<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        Self::swap_axes(a, a.shape.len() - 2, a.shape.len() - 1)
    }

    fn subtract<T: Scalar + std::ops::Neg<Output = T>>(
        a: &Ten<Self, T>,
        b: &Ten<Self, T>,
    ) -> Ten<Self, T> {
        Self::broadcast_binop(a, b, |a, b| a - b)
    }

    fn num_elements<T: Scalar>(tensor: &Ten<Self, T>) -> usize {
        tensor.shape.iter().product()
    }

    fn max_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T> {
        Self::reduce_axis(a, axis, |acc, x| if acc < x { x } else { acc })
    }

    fn sum_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T> {
        Self::reduce_axis(a, axis, |acc, x| acc + x)
    }

    fn max_zero<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = if a.data[i] >= T::zero() {
                a.data[i]
            } else {
                T::zero()
            };
        }
        CPUTensor {
            data,
            shape: a.shape.clone(),
        }
    }

    fn swap_axes<T: Scalar>(a: &Ten<Self, T>, a1: usize, a2: usize) -> Ten<Self, T> {
        let a_dim = a.shape.len();
        assert!(
            a1 < a_dim && a2 < a_dim,
            "axes ({}, {}) are out of bound for a tensor of rank {}",
            a1,
            a2,
            a_dim
        );

        if a1 == a2 {
            return a.clone();
        }

        let mut strides = vec![1; a_dim];
        for i in (0..a_dim - 1).rev() {
            strides[i] = strides[i + 1] * a.shape[i + 1];
        }

        let mut out_shape = a.shape.clone();
        out_shape.swap(a1, a2);
        strides.swap(a1, a2);

        let total: usize = out_shape.iter().product();
        let mut data = Vec::with_capacity(total);

        let mut coords = vec![0; a_dim];
        let mut a_off = 0;

        for _ in 0..total {
            data.push(a.data[a_off]);
            for d in (0..a_dim).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    a_off += strides[d];
                    break;
                }
                coords[d] = 0;
                a_off -= (out_shape[d] - 1) * strides[d];
            }
        }

        CPUTensor {
            data,
            shape: out_shape,
        }
    }

    fn ln<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        let data: Vec<_> = a.data.iter().map(|&x| x.ln()).collect();
        CPUTensor {
            data,
            shape: a.shape.clone(),
        }
    }

    fn sqrt<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        let data = a.data.iter().map(|&x| x.sqrt()).collect();
        CPUTensor {
            data,
            shape: a.shape.clone(),
        }
    }
}

impl CPUBackend {
    fn broadcast_binop<T: Copy, C>(
        a: &CPUTensor<T>,
        b: &CPUTensor<T>,
        op: impl Fn(T, T) -> C,
    ) -> CPUTensor<C> {
        if a.shape == b.shape {
            let data: Vec<_> = a
                .data
                .iter()
                .zip(&b.data)
                .map(|(&x, &y)| op(x, y))
                .collect();
            return CPUTensor {
                data: data,
                shape: a.shape.clone(),
            };
        }

        let rank = a.shape.len().max(b.shape.len());
        let (mut out_shape, mut a_strides, mut b_strides) =
            (vec![1; rank], vec![0; rank], vec![0; rank]);
        let (mut a_st, mut b_st) = (1, 1);

        for i in (0..rank).rev() {
            let ad = a
                .shape
                .get(a.shape.len().wrapping_sub(rank - i))
                .copied()
                .unwrap_or(1);
            let bd = b
                .shape
                .get(b.shape.len().wrapping_sub(rank - i))
                .copied()
                .unwrap_or(1);
            assert!(
                ad == bd || ad == 1 || bd == 1,
                "Cannot broadcast {:?} and {:?}",
                a.shape,
                b.shape
            );

            out_shape[i] = ad.max(bd);
            if ad > 1 {
                a_strides[i] = a_st;
                a_st *= ad
            }
            if bd > 1 {
                b_strides[i] = b_st;
                b_st *= bd
            }
        }

        let total: usize = out_shape.iter().product();
        let mut data = Vec::with_capacity(total);
        let mut coords = vec![0; rank];
        let (mut a_off, mut b_off) = (0, 0);

        for _ in 0..total {
            data.push(op(a.data[a_off], b.data[b_off]));
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    a_off += a_strides[d];
                    b_off += b_strides[d];
                    break;
                }
                coords[d] = 0;
                a_off -= (out_shape[d] - 1) * a_strides[d];
                b_off -= (out_shape[d] - 1) * b_strides[d];
            }
        }

        CPUTensor {
            data,
            shape: out_shape,
        }
    }

    fn reduce_axis<T: Scalar>(
        a: &Ten<Self, T>,
        axis: usize,
        op: impl Fn(T, T) -> T,
    ) -> Ten<Self, T> {
        let a_dim = a.shape.len();
        assert!(
            axis < a_dim,
            "axis {} out of bounds for tensor of rank {}",
            axis,
            a_dim
        );
        let axis_len = a.shape[axis];
        assert!(axis_len > 0, "cannot reduce along empty axis {}", axis);

        let outer: usize = a.shape[..axis].iter().product();
        let inner: usize = a.shape[axis + 1..].iter().product();
        let mut data = Vec::with_capacity(outer * inner);

        for o in 0..outer {
            let base = o * axis_len * inner;
            for i in 0..inner {
                let mut acc = a.data[base + i];
                for k in 1..axis_len {
                    acc = op(acc, a.data[base + k * inner + i]);
                }
                data.push(acc);
            }
        }

        let mut out_shape = a.shape.clone();
        out_shape[axis] = 1;

        CPUTensor {
            data,
            shape: out_shape,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_test_simple_ops() {
        crate::backend::tests::test_simple_ops::<CPUBackend>();
    }

    #[test]
    fn cpu_test_axis_stuff() {
        crate::backend::tests::test_axis_stuff::<CPUBackend>();
    }
}
