from IR_Definition.ir import Device, Graph, OpNode, OpType, Storage, TensorValue


def test_ir_objects_can_be_created():
    storage_a = Storage("A_storage", Device.CUDA)
    storage_b = Storage("B_storage", Device.CUDA)

    a = TensorValue("A", (2, 3), storage=storage_a)
    b = TensorValue("B", (3, 4), storage=storage_b)
    c = TensorValue("C", (2, 4))

    matmul = OpNode(
        op_type=OpType.MATMUL,
        inputs=[a, b],
        outputs=[c],
    )

    c.producer = matmul

    graph = Graph(
        inputs=[a, b],
        nodes=[matmul],
        outputs=[c],
    )

    assert a.shape == (2, 3)
    assert b.shape == (3, 4)
    assert c.shape == (2, 4)
    assert c.producer is matmul
    assert graph.nodes == [matmul]
    assert a.storage is not None
    assert a.storage.device == Device.CUDA