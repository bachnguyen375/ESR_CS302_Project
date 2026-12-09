import onnx

model = onnx.load("model_zoo/SPAN_int8.onnx")

op_counts = {}

for node in model.graph.node:
    op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

print(op_counts)