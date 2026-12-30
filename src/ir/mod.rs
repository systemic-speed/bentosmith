use serde::{Serialize, Deserialize};

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
enum OpKind {
    Input {name: String},
    Weight {weight_id: usize, trainable: bool},
    Constant {value: f64},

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

    Custom {op_name: String, attrs: Vec<f64>}
}

