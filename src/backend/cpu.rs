//! CPU Backends: this is bentosmith's implementation of a row major flat cpu vector acting as the tensor.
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
        CPUTensor{data: vec![T::zero(); shape.iter().product()], shape: shape.to_vec()}
    }

    fn add<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(a.shape == b.shape, "A Tensor of shape {:?} can't be added to another tensor of shape {:?}", a.shape, b.shape);
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i] + b.data[i]
        }

        CPUTensor{data, shape: a.shape.clone()}
    }

    fn multiply<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(a.shape == b.shape, "A Tensor of shape {:?} can't be multiplied by another tensor of shape {:?}", a.shape, b.shape);
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i] * b.data[i]
        }

        CPUTensor{data, shape: a.shape.clone()}
    }

    fn divide<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(a.shape == b.shape, "A Tensor of shape {:?} can't be multiplied by another tensor of shape {:?}", a.shape, b.shape);
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i] / b.data[i]
        }

        CPUTensor{data, shape: a.shape.clone()}
    }

    fn exp<T: Scalar + Float>(a: &Ten<Self, T>) -> Ten<Self, T> {
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = a.data[i].exp()
        }
        CPUTensor {data, shape: a.shape.clone()}
    }

    fn from_vec<T: Scalar>(shape: &[usize], data: &[T]) -> Ten<Self, T> {
        
        CPUTensor {data: data.to_vec(), shape: shape.to_vec()}
    }

    fn to_vec<T: Scalar>(tensor: &Ten<Self, T>) -> Vec<T> {
        tensor.data.clone()
    }

    fn neg<T: Scalar + std::ops::Neg<Output = T>>(a: &Ten<Self, T>) -> Ten<Self, T> {
        CPUTensor{data: a.data.iter().map(|&x| -x).collect(), shape: a.shape.clone()}
    }

    fn shape<T: Scalar>(a: &Ten<Self, T>) -> &[usize] {
        &a.shape
    }

    fn matmul<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert_eq!(a.shape.len(), 2, "matmul expects 2D tensor for a, got {:?}", a.shape);
        assert_eq!(b.shape.len(), 2, "matmul expects 2D tensor for b, got {:?}", b.shape);
        
        let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
        assert_eq!(k, b.shape[0], "matmul inner dimensions mismatch: {} vs {}", k, b.shape[0]);
        let data = a.data
            .chunks_exact(k)
            .flat_map(|a_row| {
                (0..n).map(move |j| {
                    a_row
                        .iter()
                        .zip(b.data.chunks_exact(n))
                        .fold(T::zero(), |acc, (&a_val, b_row)| acc + a_val * b_row[j])
                })
            })
            .collect();

            CPUTensor{data, shape: vec![m, n]}
    }

    fn transpose<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        assert_eq!(a.shape.len(), 2, "transpose expects a 2D tensor, not a {:?}D tensor", a.shape.len());
        let (rows, cols) = (a.shape[0], a.shape[1]);

        let data = (0..cols).flat_map(|c| { 
            a.data.chunks_exact(cols)
                  .map(move |row| row[c])}).collect();
        CPUTensor{data, shape: vec![cols, rows]}
        
    }

    fn subtract<T: Scalar + std::ops::Neg<Output = T>>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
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
                CPUTensor { data, shape: vec![1, cols] }
            }
            1 => {
                let data = a.data
                    .chunks_exact(cols)
                    .map(|row| {
                        row.iter()
                            .copied()
                            .reduce(|acc, x| if x > acc { x } else { acc })
                            .unwrap()
                    })
                    .collect();
                CPUTensor { data, shape: vec![rows, 1] }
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
                CPUTensor { data, shape: vec![1, cols] }
            }
            1 => {
                let data = a.data
                    .chunks_exact(cols)
                    .map(|row| row.iter().fold(T::zero(), |acc, &x| acc + x))
                    .collect();
                CPUTensor { data, shape: vec![rows, 1] }
            }
            _ => panic!("invalid axis {} for 2D tensor", axis),
        }
    }

    fn max_zero<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        let mut data = vec![T::zero(); Self::num_elements(a)];
        for i in 0..Self::num_elements(a) {
            data[i] = if a.data[i] >= T::zero() { a.data[i] } else { T::zero() };
        }
        CPUTensor { data, shape: a.shape.clone() }
    }
}

