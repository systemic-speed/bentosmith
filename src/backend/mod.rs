//! Backend: The main part of bentosmith that allows it to have multiple backends. contains:
//! 1. Scalar: a numerical trait alias that allows bentosmith's tensors to execute operations (just a trait alias I added)
//! 2. Backend: a trait that defines all backends which bentosmith can run and use, contains basic numerical operators, relu, max_axis, sum_axis and number of elements for a tensor
//! 3. Ten: a type alias that defines all tensors or tensor like objects associated with a backend (anybody who looks like a tensor and has Clone, Sync and Send)

use num_traits::{Float, NumAssign};

pub mod cpu;
pub mod ndarray;

/// Scalar: Defines all numeric classes that bentosmith can use. Uses the traits: [Num], [NumCast], [PartialOrd] and basic thread safety ([Copy] + [Send] + 'static)
pub trait Scalar: Float + Clone + NumAssign + Send + Sync + 'static {}
impl<T: Float + Clone + NumAssign + Send + Sync + 'static> Scalar for T {}

type Ten<B, T> = <B as Backend>::Tensor<T>;

/// Backend: a trait that defines a backend that bentosmith can use
pub trait Backend: Clone + 'static {
    /// type alias for tensors in a backend
    type Tensor<T: Scalar>: Clone + Sync + Send;
    /// creates a Tensor with only zeros
    fn zeros<T: Scalar>(shape: &[usize]) -> Ten<Self, T>;
    /// creates a tensor from a flat, row major vector (rows are next to each other while columns are split) and a shape
    fn from_vec<T: Scalar>(shape: &[usize], data: &[T]) -> Ten<Self, T>;
    /// makes a flat, row major vector (rows are next to each other while columns are split) from a vector
    fn to_vec<T: Scalar>(tensor: &Ten<Self, T>) -> Vec<T>;
    /// reshapes a vector into the given shape (NOTE: the shape should imply that the tensor has the same number of elements as it has now)
    fn reshape<T: Scalar>(shape: &[usize], tensor: &Ten<Self, T>) -> Ten<Self, T>;
    /// swaps 2 axes in a tensor and the axes' contents
    fn swap_axes<T: Scalar>(a: &Ten<Self, T>, a1: usize, a2: usize) -> Ten<Self, T>;

    /// adds 2 tensors together
    fn add<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T>;
    /// multiplies 2 tensors via their elements (element wise multiplication)
    fn multiply<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T>;
    /// Changes the sign of a tensor (multiplies it by -1)
    fn neg<T: Scalar + std::ops::Neg<Output = T>>(a: &Ten<Self, T>) -> Ten<Self, T>;
    /// divides 2 tensors via their elements (element wise division)
    fn divide<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T>;
    /// subtracts 2 tensors together (a-b = a + (-b))
    fn subtract<T: Scalar + std::ops::Neg<Output = T>>(
        a: &Ten<Self, T>,
        b: &Ten<Self, T>,
    ) -> Ten<Self, T> {
        Self::add(a, &Self::neg(b))
    }
    /// does the operation e^(tensor elements), where e is euler's number, approx 2.718
    fn exp<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T>;
    /// executes the ReLU operation on the elements of a tensor (ReLU(a) = max(a, 0))
    fn max_zero<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T>;
    /// returns the shape of a tensor
    fn shape<T: Scalar>(a: &Ten<Self, T>) -> &[usize];
    /// returns the number of elements in a tensor
    fn num_elements<T: Scalar>(tensor: &Ten<Self, T>) -> usize {
        Self::shape(tensor).iter().product()
    }
    /// does the operation ln(tensor) where ln is the natural log
    fn ln<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T>;
    /// does the operation sqrt(a) on the elements of the tensor, where sqrt is the square root
    fn sqrt<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T>;

    // Linear Algebra
    /// multipiles a matrix with shape `[m, k]` with a matrix of shape `[k, n]` and returns a matrix of shape `[m, n]`
    fn matmul<T: Scalar>(a: &Ten<Self, T>, b: &Ten<Self, T>) -> Ten<Self, T>;
    /// flips the last 2 dimensions of a tensor
    fn transpose<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T>;
    /// sums up all the values on a specific axis, keeping the reuced dimension
    fn sum_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T>;
    /// returns the maximum value on a specific axis, keeping the reduced dimension
    fn max_axis<T: Scalar>(a: &Ten<Self, T>, axis: usize) -> Ten<Self, T>;
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn test_simple_ops<B: Backend>() {
        let b = B::from_vec(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let a = B::from_vec(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);

        let c = B::matmul(&a, &b);
        assert!(B::shape(&c) == vec![2, 2]);
        assert!(B::to_vec(&c) == vec![19.0, 22.0, 43.0, 50.0]);

        let sum = B::add(&a, &b);
        let diff = B::subtract(&a, &b);
        let product = B::multiply(&a, &b);
        let quotient = B::divide(&a, &b);
        let relu = B::max_zero(&a);
        let a_t = B::transpose(&a);
        assert!(B::to_vec(&sum) == vec![6.0, 8.0, 10.0, 12.0]);
        assert!(B::to_vec(&diff) == vec![-4.0, -4.0, -4.0, -4.0]);
        assert!(B::to_vec(&product) == vec![5.0, 12.0, 21.0, 32.0]);
        assert!(B::to_vec(&quotient) == vec![1.0 / 5.0, 2.0 / 6.0, 3.0 / 7.0, 4.0 / 8.0]);
        assert!(B::to_vec(&relu) == vec![1.0, 2.0, 3.0, 4.0]);
        assert!(B::to_vec(&a_t) == vec![1.0, 3.0, 2.0, 4.0]);

        let a3 = B::from_vec::<f32>(&[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b3 = B::from_vec::<f32>(&[1, 2, 3], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        B::transpose(&b3);

        let c3 = B::matmul(&a3, &B::transpose(&b3));
        assert!(B::shape(&c3) == &[1, 2, 2]);
        assert!(B::to_vec(&c3) == vec![50.0, 68.0, 122.0, 167.0]);
    }

    pub fn test_axis_stuff<B: Backend>() {
        let a = B::from_vec(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let max0 = B::max_axis(&a, 0);
        let max1 = B::max_axis(&a, 1);

        let sum0 = B::sum_axis(&a, 0);
        let sum1 = B::sum_axis(&a, 1);

        assert!(B::shape(&max0) == vec![1, 2]);
        assert!(B::shape(&max1) == vec![2, 1]);

        assert!(B::shape(&sum0) == vec![1, 2]);
        assert!(B::shape(&sum1) == vec![2, 1]);

        assert!(B::to_vec(&max1) == vec![2.0, 4.0]);
        assert!(B::to_vec(&max0) == vec![3.0, 4.0]);
        assert!(B::to_vec(&sum1) == vec![3.0, 7.0]);
        assert!(B::to_vec(&sum0) == vec![4.0, 6.0]);

        let b = B::from_vec(
            &[2, 2, 3],
            &((1..=12).map(|x| x as f32).collect::<Vec<f32>>()),
        );

        let max0 = B::max_axis(&b, 0);
        let sum0 = B::sum_axis(&b, 0);

        assert!(B::shape(&max0) == &[1, 2, 3]);
        assert!(B::shape(&sum0) == &[1, 2, 3]);
        // [1 2 3]     [7 8 9]
        // [4 5 6] and [10 11 12]
        assert!(B::to_vec(&max0) == vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        assert!(B::to_vec(&sum0) == vec![8.0, 10.0, 12.0, 14.0, 16.0, 18.0]);
    }
}
