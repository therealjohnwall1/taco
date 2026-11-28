

def test_infer_shape_on_intermediate_tensor_nodes():
    from DSL import Tensor, infer_shape, linear
    import numpy as np

    x = Tensor(np.ones((4, 8), dtype=np.float32))
    w = Tensor(np.ones((8, 3), dtype=np.float32))
    b = Tensor(np.ones((3,), dtype=np.float32))
    assert infer_shape(linear(x, w, b)) == (4, 3)
