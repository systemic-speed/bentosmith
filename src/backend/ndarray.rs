//! Ndarray Backends: this is bentosmith's ndarray backend, using an [ArrayD] as the tensor
//! contains: [NdarrayTensor], [NdarrayBackend]
//! 
//! NOTE: this backend CAN support multidimensional tensors, so if you are planning to use bentosmtih for deep learning, use this backend


use super::{Backend, Scalar, Ten};
use ndarray::{Axis, Ix2, Ix3, IxDyn, prelude::ArrayD, stack};

/// NdarrayTensor: a type alias that is just [ArrayD]
pub type NdarrayTensor<T> = ArrayD<T>;

/// NdarrayBackend: a bentosmith backend that uses an [ArrayD] as the tensor
#[derive(Clone)]
pub struct NdarrayBackend {}

impl Backend for NdarrayBackend {
    type Tensor<T: Scalar> = NdarrayTensor<T>;
    fn zeros<T: Scalar>(shape: &[usize]) -> Ten<Self, T> {
        NdarrayTensor::zeros(shape)
    }

    fn from_vec<T: Scalar>(shape: &[usize], data: &[T]) -> Ten<Self, T> {
        NdarrayTensor::from_shape_vec(shape, data.to_vec())
            .expect("Shape dimensions do not match data slice length")
    }

    fn to_vec<T: Scalar>(tensor: &Ten<Self, T>) -> Vec<T> {
        tensor.iter().cloned().collect()
    }

    fn reshape<T:Scalar>(shape: &[usize], tensor: &Ten<Self, T>) -> Ten<Self, T> {
        tensor.as_standard_layout().into_owned().into_shape_with_order(IxDyn(shape)).unwrap()
    }

    fn add<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        a + b
    }

    fn subtract<T: Scalar + std::ops::Neg<Output = T>>(
        a: &Ten<Self, T>,
        b: &Ten<Self, T>,
    ) -> Ten<Self, T> {
        a - b
    }

    fn multiply<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        a * b
    }

    fn divide<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        a / b
    }

    fn matmul<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T> {
        assert!(
            a.shape().len() >= 2,
            "matmul expects 2D tensor for a, got {:?}",
            a.shape()
        );
        assert!(
            b.shape().len() >= 2,
            "matmul expects 2D tensor for b, got {:?}",
            b.shape()
        );

        let a_shape = a.shape();
        let b_shape = b.shape();

        let (m, k) = (a_shape[a_shape.len() - 2], a_shape[a_shape.len() - 1]);
        let (k2, n) = (b_shape[b_shape.len() - 2], b_shape[b_shape.len() - 1]);

        assert_eq!(k, k2, "matmul inner dimensions mismatch: {} vs {}", k, k2);

        if a_shape.len() == 2 && b_shape.len() == 2 {
            return a
                .view()
                .into_dimensionality::<Ix2>()
                .unwrap()
                .dot(&b.view().into_dimensionality::<Ix2>().unwrap())
                .into_dyn();
        }

        if b_shape.len() == 2 {
            let rows = a_shape[..a_shape.len() - 1].iter().product();
            let a_contig = a.as_standard_layout();
            let a_2d = a_contig.view().into_shape_with_order(Ix2(rows, k)).unwrap();
            let b_2d = b.view().into_dimensionality::<Ix2>().unwrap();
            let mut out_shape = a_shape[..a_shape.len() - 1].to_vec();
            out_shape.push(n);
            return a_2d
                .dot(&b_2d)
                .into_shape_with_order(IxDyn(&out_shape))
                .unwrap();
        }

        let a_batch = &a_shape[..a_shape.len() - 2];
        let b_batch = &b_shape[..b_shape.len() - 2];
        let batch_rank = a_batch.len().max(b_batch.len());

        let mut out_shape = Vec::with_capacity(batch_rank + 2);
        for i in 0..batch_rank {
            let ad = a_batch
                .get(a_batch.len().wrapping_sub(batch_rank - i))
                .copied()
                .unwrap_or(1);
            let bd = b_batch
                .get(b_batch.len().wrapping_sub(batch_rank - i))
                .copied()
                .unwrap_or(1);

            assert!(
                ad == bd || ad == 1 || bd == 1,
                "incomplete batch shapes: {:?} vs {:?}",
                a_batch,
                b_batch
            );
            out_shape.push(ad.max(bd));
        }
        let total_batches = out_shape.iter().product();

        out_shape.extend_from_slice(&[m, k]);
        let a_3d_bind = a
            .broadcast(IxDyn(&out_shape))
            .expect("Failed to broadcast LHS");
        let a_3d = a_3d_bind.as_standard_layout()
            .into_shape_with_order(Ix3(total_batches, m, k))
            .unwrap();

        out_shape[batch_rank] = k;
        out_shape[batch_rank + 1] = n;

        let b_3d_bind = b
            .broadcast(IxDyn(&out_shape))
            .expect("Failed to broadcast RHS");

        let b_3d = b_3d_bind.as_standard_layout()
            .into_shape_with_order(Ix3(total_batches, k, n))
            .unwrap();

        let slices: Vec<_> = a_3d
            .axis_iter(Axis(0))
            .zip(b_3d.axis_iter(Axis(0)))
            .map(|(lhs, rhs)| lhs.dot(&rhs))
            .collect();

        let views: Vec<_> = slices.iter().map(|s| s.view()).collect();
        out_shape[batch_rank] = m;
        out_shape[batch_rank + 1] = n;

        stack(Axis(0), &views)
            .unwrap()
            .into_shape_with_order(IxDyn(&out_shape))
            .unwrap()
    }

    fn shape<T: Scalar>(a: &Ten<Self, T>) -> &[usize] {
        a.shape()
    }

    fn exp<T: Scalar + num_traits::Float>(a: &Ten<Self, T>) -> Ten<Self, T> {
        a.exp()
    }

    fn neg<T: Scalar + std::ops::Neg<Output = T>>(a: &Ten<Self, T>) -> Ten<Self, T> {
        a.mapv(|x| -x)
    }

    fn transpose<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        let ndim = a.ndim();
        assert!(ndim >= 2, "transpose needs rank >= 2");

        let mut out = a.view();
        out.swap_axes(ndim - 1, ndim - 2);
        out.as_standard_layout().into_owned()
    }

    fn num_elements<T: Scalar>(tensor: &Ten<Self, T>) -> usize {
        tensor.len()
    }

    fn max_zero<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T> {
        a.mapv(|x| if x >= T::zero() { x } else { T::zero() })
    }

    fn max_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T> {
        a.map_axis(Axis(axis), |lane| {
            lane.iter()
                .copied()
                .reduce(|acc, x| if x > acc { x } else { acc })
                .expect("max_axis can't computer max along an empty tensor")
        })
        .insert_axis(Axis(axis))
    }

    fn sum_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T> {
        a.sum_axis(Axis(axis)).insert_axis(Axis(axis))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_ops() {
        let b = NdarrayBackend::from_vec(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let a = NdarrayBackend::from_vec(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);

        let c = NdarrayBackend::matmul(&a, &b);
        assert!(c.shape() == vec![2, 2]);
        assert!(NdarrayBackend::to_vec(&c) == vec![19.0, 22.0, 43.0, 50.0]);

        let sum = NdarrayBackend::add(&a, &b);
        let diff = NdarrayBackend::subtract(&a, &b);
        let product = NdarrayBackend::multiply(&a, &b);
        let quotient = NdarrayBackend::divide(&a, &b);
        let relu = NdarrayBackend::max_zero(&a);
        let a_t = NdarrayBackend::transpose(&a);
        assert!(NdarrayBackend::to_vec(&sum)== vec![6.0, 8.0, 10.0, 12.0]);
        assert!(NdarrayBackend::to_vec(&diff) == vec![-4.0, -4.0, -4.0, -4.0]);
        assert!(NdarrayBackend::to_vec(&product) == vec![5.0, 12.0, 21.0, 32.0]);
        assert!(NdarrayBackend::to_vec(&quotient) == vec![1.0 / 5.0, 2.0 / 6.0, 3.0 / 7.0, 4.0 / 8.0]);
        assert!(NdarrayBackend::to_vec(&relu) == vec![1.0, 2.0, 3.0, 4.0]);
        assert!(NdarrayBackend::to_vec(&a_t) == vec![1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn test_axis_stuff() {
        let a = NdarrayBackend::from_vec(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let max0 = NdarrayBackend::max_axis(&a, 0);
        let max1 = NdarrayBackend::max_axis(&a, 1);

        let sum0 = NdarrayBackend::sum_axis(&a, 0);
        let sum1 = NdarrayBackend::sum_axis(&a, 1);

        assert!(max0.shape() == vec![1, 2]);
        assert!(max1.shape() == vec![2, 1]);

        assert!(sum0.shape() == vec![1, 2]);
        assert!(sum1.shape() == vec![2, 1]);

        assert!(NdarrayBackend::to_vec(&max1) == vec![2.0, 4.0]);
        assert!(NdarrayBackend::to_vec(&max0) == vec![3.0, 4.0]);
        assert!(NdarrayBackend::to_vec(&sum1) == vec![3.0, 7.0]);
        assert!(NdarrayBackend::to_vec(&sum0) == vec![4.0, 6.0]);
    }
}

