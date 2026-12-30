//! Backend: The main part of bentosmith that allows it to have multiple backends. contains:
//! 1. Scalar: a numerical trait alias that allows bentosmith's tensors to execute operations (just a trait alias I added)
//! 2. Backend: a trait that defines all backends which bentosmith can run and use, contains basic numerical operators, relu, max_axis, sum_axis and number of elements for a tensor
//! 3. Ten: a type alias that defines all tensors or tensor like objects associated with a backend (anybody who looks like a tensor and has Clone, Sync and Send)

use num_traits::{Float, Num, NumCast};

pub mod cpu;
pub mod ndarray;

/// Scalar: Defines all numeric classes that bentosmith can use. Uses the traits: [Num], [NumCast], [PartialOrd] and basic thread safety ([Copy] + [Send] + 'static)
pub trait Scalar: Num + NumCast + PartialOrd + Copy + Send + Sync + 'static {}
impl<T: Num + NumCast + PartialOrd + Copy + Send + Sync + 'static> Scalar for T {}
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
    fn exp<T: Scalar + Float>(a: &Ten<Self, T>) -> Ten<Self, T>;
    /// executes the ReLU operation on the elements of a tensor (ReLU(a) = max(a, 0))
    fn max_zero<T: Scalar>(a: &Ten<Self, T>) -> Ten<Self, T>;
    /// returns the shape of a tensor
    fn shape<T: Scalar>(a: &Ten<Self, T>) -> &[usize];
    /// returns the number of elements in a tensor
    fn num_elements<T: Scalar>(tensor: &Ten<Self, T>) -> usize {
        Self::shape(tensor).iter().product()
    }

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
