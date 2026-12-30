//! CPU Backends: this is bentosmith's implementation of a row major flat cpu vector acting as the tensor.
//! contains: [CPUBackend], [CPUTensor]
//! 
//! NOTE: currently, only 2D operations are supported (transpose flips, and you only have axis 0 and axis 1)

use super::{Backend, Scalar, Ten};
use num_traits::Float;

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

    fn reshape<T:Scalar>(shape: &[usize], tensor: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(Self::num_elements(tensor) == shape.iter().product::<usize>(), "To reshape a tensor, you need to make the shape imply that it has the same number of elements as the tensor, but the tensor has {:?} elements, while the shape implies that the tensor should have {:?} elements", Self::num_elements(tensor), shape.iter().product::<usize>());
        CPUTensor {data: tensor.data.clone(), shape: shape.to_vec()}
    }

    fn add<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(
            a.shape == b.shape,
            "A Tensor of shape {:?} can't be added to another tensor of shape {:?}",
            a.shape,
            b.shape
        );
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i] + b.data[i]
        }

        CPUTensor {
            data,
            shape: a.shape.clone(),
        }
    }

    fn multiply<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(
            a.shape == b.shape,
            "A Tensor of shape {:?} can't be multiplied by another tensor of shape {:?}",
            a.shape,
            b.shape
        );
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i] * b.data[i]
        }

        CPUTensor {
            data,
            shape: a.shape.clone(),
        }
    }

    fn divide<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(
            a.shape == b.shape,
            "A Tensor of shape {:?} can't be multiplied by another tensor of shape {:?}",
            a.shape,
            b.shape
        );
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i] / b.data[i]
        }

        CPUTensor {
            data,
            shape: a.shape.clone(),
        }
    }

    fn exp<T: Scalar + Float>(a: &Ten<Self, T>) -> Ten<Self, T> {
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i].exp()
        }
        CPUTensor {
            data,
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
        assert_eq!(
            a.shape.len(),
            2,
            "matmul expects 2D tensor for a, got {:?}",
            a.shape
        );
        assert_eq!(
            b.shape.len(),
            2,
            "matmul expects 2D tensor for b, got {:?}",
            b.shape
        );

        let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
        assert_eq!(
            k, b.shape[0],
            "matmul inner dimensions mismatch: {} vs {}",
            k, b.shape[0]
        );

        let mut data = vec![T::zero(); m * n];

        for (a_row, out_row) in a.data.chunks_exact(k).zip(data.chunks_exact_mut(n)) {
            for (&a_val, b_row) in a_row.iter().zip(b.data.chunks_exact(n)) {
                for (out_val, &b_val) in out_row.iter_mut().zip(b_row.iter()) {
                    *out_val = *out_val + a_val * b_val
                }
            }
        }

        CPUTensor {
            data,
            shape: vec![m, n],
        }
    }

    fn transpose<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        assert_eq!(
            a.shape.len(),
            2,
            "transpose expects a 2D tensor, not a {:?}D tensor",
            a.shape.len()
        );
        let (rows, cols) = (a.shape[0], a.shape[1]);

        let data = (0..cols)
            .flat_map(|c| a.data.chunks_exact(cols).map(move |row| row[c]))
            .collect();
        CPUTensor {
            data,
            shape: vec![cols, rows],
        }
    }

    fn subtract<T: Scalar + std::ops::Neg<Output = T>>(
        a: &Ten<Self, T>,
        b: &Ten<Self, T>,
    ) -> Ten<Self, T> {
        Self::add(a, &Self::neg(b))
    }

    fn num_elements<T: Scalar>(tensor: &Ten<Self, T>) -> usize {
        tensor.shape.iter().product()
    }

    fn max_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T> {
        assert_eq!(a.shape.len(), 2, "max_axis expects a 2D tensor");
        let (rows, cols) = (a.shape[0], a.shape[1]);
        assert!(rows > 0 && cols > 0, "max_axis can't take empty dimensions");

        match axis {
            0 => {
                let data = (0..cols)
                    .map(|c| {
                        a.data
                            .chunks_exact(cols)
                            .map(|row| row[c])
                            .reduce(|acc, x| if x > acc { x } else { acc })
                            .unwrap()
                    })
                    .collect();
                CPUTensor {
                    data,
                    shape: vec![1, cols],
                }
            }
            1 => {
                let data = a
                    .data
                    .chunks_exact(cols)
                    .map(|row| {
                        row.iter()
                            .copied()
                            .reduce(|acc, x| if x > acc { x } else { acc })
                            .unwrap()
                    })
                    .collect();
                CPUTensor {
                    data,
                    shape: vec![rows, 1],
                }
            }
            _ => panic!("invalid axis {} for 2D tensor", axis),
        }
    }

    fn sum_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T> {
        assert_eq!(a.shape.len(), 2, "sum_axis expects a 2D tensor");
        let (rows, cols) = (a.shape[0], a.shape[1]);
        assert!(rows > 0 && cols > 0, "sum_axis can't take empty dimensions");

        match axis {
            0 => {
                let data = (0..cols)
                    .map(|c| {
                        a.data
                            .chunks_exact(cols)
                            .fold(T::zero(), |acc, row| acc + row[c])
                    })
                    .collect();
                CPUTensor {
                    data,
                    shape: vec![1, cols],
                }
            }
            1 => {
                let data = a
                    .data
                    .chunks_exact(cols)
                    .map(|row| row.iter().fold(T::zero(), |acc, &x| acc + x))
                    .collect();
                CPUTensor {
                    data,
                    shape: vec![rows, 1],
                }
            }
            _ => panic!("invalid axis {} for 2D tensor", axis),
        }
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
    
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_ops() {
        let b = CPUBackend::from_vec(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let a = CPUBackend::from_vec(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);

        let c = CPUBackend::matmul(&a, &b);
        assert!(c.shape == vec![2, 2]);
        assert!(c.data == vec![19.0, 22.0, 43.0, 50.0]);

        let sum = CPUBackend::add(&a, &b);
        let diff = CPUBackend::subtract(&a, &b);
        let product = CPUBackend::multiply(&a, &b);
        let quotient = CPUBackend::divide(&a, &b);
        let relu = CPUBackend::max_zero(&a);
        let a_t = CPUBackend::transpose(&a);
        assert!(sum.data == vec![6.0, 8.0, 10.0, 12.0]);
        assert!(diff.data == vec![-4.0, -4.0, -4.0, -4.0]);
        assert!(product.data == vec![5.0, 12.0, 21.0, 32.0]);
        assert!(quotient.data == vec![1.0 / 5.0, 2.0 / 6.0, 3.0 / 7.0, 4.0 / 8.0]);
        assert!(relu.data == vec![1.0, 2.0, 3.0, 4.0]);
        assert!(a_t.data == vec![1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn test_axis_stuff() {
        let a = CPUBackend::from_vec(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let max0 = CPUBackend::max_axis(&a, 0);
        let max1 = CPUBackend::max_axis(&a, 1);

        let sum0 = CPUBackend::sum_axis(&a, 0);
        let sum1 = CPUBackend::sum_axis(&a, 1);

        assert!(max0.shape == vec![1, 2]);
        assert!(max1.shape == vec![2, 1]);

        assert!(sum0.shape == vec![1, 2]);
        assert!(sum1.shape == vec![2, 1]);

        assert!(max1.data == vec![2.0, 4.0]);
        assert!(max0.data == vec![3.0, 4.0]);
        assert!(sum1.data == vec![3.0, 7.0]);
        assert!(sum0.data == vec![4.0, 6.0]);
    }
}
