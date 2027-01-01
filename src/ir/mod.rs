//! IR utitlites: the part of bentosmith that allows it to store and use its computation graphs using serde (just json in rust)
//! contains:
//! 1. [OpKind]: an enum containing all serializeable operations along with a custom operation for specific tasks
//! 2. [SymbolicTensor]: the basis of bentosmith's computation graph, defined to be a tensor like class that cna act like a tensor, but doesn't actually have tensor data
//! 3. [Node]: a class representing a node in a computation graph ([GraphIR])
//! 4. [GraphIR]: a class representing a computation graph.

use std::{cell::RefCell, rc::Rc};
use serde::{Deserialize, Serialize};
use auto_ops::{impl_op_ex, impl_op, impl_op_ex_commutative};
use crate::backend::Scalar;

/// OpKind: an enum containing all of the operations that can be done on a tensor (or a very well disguised [SymbolicTensor])
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub enum OpKind {
    /// defines an input to a [GraphIR]
    Input {name: String},
    /// defines a [SymbolicTensor] as a weight
    Weight {weight_id: usize, trainable: bool},
    /// defines a constant
    Constant {value: dyn Scalar},

    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Exp,

    Ln,
    Sqrt,
    MaxZero,

    MatMul,
    Transpose,
    Reshape {new_shape: Vec<usize>},
    SumAxis {axis: usize},
    MaxAxis {axis: usize},
    SwapAxes {a1: usize, a2: usize},

    Custom {op_name: String, attrs: Vec<f64>}
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GraphIR {
    pub outputs: Vec<usize>,
    pub inputs: Vec<usize>,
    pub nodes: Vec<Node>
}

#[derive(Debug, Clone)]
pub struct SymbolicTensor {
    pub id: usize,
    pub shape: Vec<usize>,
    pub graph: Rc<RefCell<GraphIR>>
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Node {
    pub id: usize,
    pub inputs: Vec<usize>,
    pub shape: Vec<usize>,
    pub op: OpKind
}

impl SymbolicTensor {
    fn emit(&self, input_ids: Vec<usize>, shape: Vec<usize>, op: OpKind) -> SymbolicTensor {
        let mut g = self.graph.borrow_mut();
        let new_id = g.nodes.len();

        g.nodes.push(
            Node {id: new_id, inputs: input_ids, shape: shape.clone(), op}
        );

        SymbolicTensor {
            id: new_id,
            shape,
            graph: Rc::clone(&self.graph)
        }
    }
}

pub fn broadcast_sym_tensor(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String>{
    let max_dim = a.len().max(b.len());
    let mut pad_a = vec![1; max_dim];
    pad_a[max_dim - a.len()..].copy_from_slice(a);

    let mut pad_b = vec![1; max_dim];
    pad_b[max_dim - b.len()..].copy_from_slice(b);

    let mut out = Vec::with_capacity(max_dim);

    for (&a_axis, &b_axis) in pad_a.iter().zip(pad_b.iter()) {
        if a_axis == b_axis {
            out.push(a_axis);
        } else if a_axis == 1 {
            out.push(b_axis);
        } else if b_axis == 1 {
            out.push(a_axis);
        } else {
            return Err(format!("Cannot broadcast {:?} and {:?} to each other (can't change shape to be used in operations)", a, b));
        }
    }
    Ok(out)
}

impl AsRef<SymbolicTensor> for SymbolicTensor {
    fn as_ref(&self) -> &SymbolicTensor {
        self
    }
}

impl SymbolicTensor {
    pub fn exp(&self) -> SymbolicTensor {
        self.emit(vec![self.id], self.shape.clone(), OpKind::Exp)
    }

    pub fn neg(&self) -> SymbolicTensor {
        self.emit(vec![self.id], self.shape.clone(), OpKind::Neg)
    }

    pub fn ln(&self) -> SymbolicTensor {
        self.emit(vec![self.id], self.shape.clone(), OpKind::Ln)
    }

    pub fn sqrt(&self) -> SymbolicTensor {
        self.emit(vec![self.id], self.shape.clone(), OpKind::Sqrt)
    }

    pub fn max_zero(&self) -> SymbolicTensor {
        self.emit(vec![self.id], self.shape.clone(), OpKind::MaxZero)
    }

    pub fn transpose(&self) -> SymbolicTensor {
        let len = self.shape.len();
        assert!(len >= 2, "To execute tranpose on a tensor, you need more than or exactly 2 axes, but you have only {} axis (or axes)", len);

        let mut out_shape = self.shape.clone();
        out_shape.swap(len - 2, len - 1);

        self.emit(vec![self.id], out_shape, OpKind::Transpose)
    }

    pub fn t(&self) -> SymbolicTensor {
        Self::transpose(self)
    }

    pub fn max_axis(&self, axis: usize) -> SymbolicTensor {
        let axes = self.shape.len();
        assert!(axis < axes, "Axis {} is out of bounds for a tensor of rank {} for the operation max_axis", axis, axes);
        let mut out_shape = self.shape.clone();
        out_shape[axis] = 1;
        self.emit(vec![self.id], out_shape, OpKind::MaxAxis {axis})
    }

    pub fn sum_axis(&self, axis: usize) -> SymbolicTensor {
        let axes = self.shape.len();
        assert!(axis < axes, "Axis {} is out of bounds for a tensor of rank {} for the operation sum_axis", axis, axes);
        let mut out_shape = self.shape.clone();
        out_shape[axis] = 1;
        self.emit(vec![self.id], out_shape, OpKind::SumAxis {axis})
    }

    pub fn swap_axis(&self, a1: usize, a2: usize) -> SymbolicTensor {
        let axes = self.shape.len();
        assert!(a1 < axes && a2 < axes, "Either axis {} or axis {} wasn't found in a tensor of rank {}", a1, a2, axes);

        let mut out_shape = self.shape.clone();
        out_shape.swap(a1, a2);

        self.emit(vec![self.id], out_shape, OpKind::SwapAxes { a1, a2 })
    }

    pub fn reshape(&self, new_shape: &[usize]) -> SymbolicTensor {
        let num_elements: usize = self.shape.iter().product();
        assert!(new_shape.iter().product::<usize>() == num_elements, "A tensor of shape {:?} can't be reshaped into a tensor of shape {:?}", num_elements, new_shape.iter().product::<usize>());

        self.emit(vec![self.id], new_shape.to_vec(), OpKind::Reshape { new_shape: new_shape.to_vec() })
    }

    pub fn matmul(&self, other: &SymbolicTensor) -> SymbolicTensor {
        assert!(self.shape.len() >= 2 && other.shape.len() >= 2, "A tensor of rank {:?} can't be mulitplied (like a matrix) with a tensor of rank {:?}", self.shape.len(), other.shape.len());

        let a_prefix = &self.shape[..self.shape.len() - 2];
        let b_prefix = &other.shape[..other.shape.len() - 2];

        let a_rank = self.shape.len();
        let b_rank = other.shape.len();
        let (m, k) = (self.shape[a_rank - 2], self.shape[a_rank - 1]);
        let (k2, n) = (other.shape[b_rank - 2], other.shape[b_rank - 1]);

        assert!(k2 == k, "for 2 tensors to be multiplied like matricies, the first one's number of rows must be equal to the second one's number of columns, but the first one has shape [.., {}, {}] wile the second one has shape [.., {}, {}]", m, k, k2, n);

        let mut out_shape = broadcast_sym_tensor(a_prefix, b_prefix).unwrap();
        out_shape.append(&mut vec![m, n]);
        self.emit(vec![self.id, other.id], out_shape, OpKind::MatMul)
    }

    pub fn constant(&self, value: dyn Scalar + 'static) -> SymbolicTensor {
        self.emit(vec![], vec![], OpKind::Constant {value: value})
    }

    pub fn input(&self, name: String) -> SymbolicTensor {
        self.emit(vec![], vec![], OpKind::Input {name: name})
    }

    pub fn weight(&self, weight_id: usize, trainable: bool) -> SymbolicTensor {
        self.emit(vec![weight_id], self.shape.clone(), OpKind::Weight { weight_id: weight_id, trainable: trainable })
    }
}

// operation impls

impl_op_ex!(+ |a: &SymbolicTensor, b: &SymbolicTensor| -> SymbolicTensor {
    let new_shape = broadcast_sym_tensor(&a.shape, &b.shape).unwrap();
    SymbolicTensor::emit(a, vec![a.id, b.id], new_shape, OpKind::Add)
});

impl_op_ex!(- |a: &SymbolicTensor, b: &SymbolicTensor| -> SymbolicTensor {
    let new_shape = broadcast_sym_tensor(&a.shape, &b.shape).unwrap();
    SymbolicTensor::emit(a, vec![a.id, b.id], new_shape, OpKind::Sub)
});
impl_op_ex!(* |a: &SymbolicTensor, b: &SymbolicTensor| -> SymbolicTensor {
    let new_shape = broadcast_sym_tensor(&a.shape, &b.shape).unwrap();
    SymbolicTensor::emit(a, vec![a.id, b.id], new_shape, OpKind::Mul)
});
impl_op_ex!(/ |a: &SymbolicTensor, b: &SymbolicTensor| -> SymbolicTensor {
    let new_shape = broadcast_sym_tensor(&a.shape, &b.shape).unwrap();
    SymbolicTensor::emit(a, vec![a.id, b.id], new_shape, OpKind::Div)
});

impl_op!(- |a: &SymbolicTensor| -> SymbolicTensor {
    a.neg()
});
