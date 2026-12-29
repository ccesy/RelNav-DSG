#!/usr/bin/env python3
"""Freeze AirSLAM's merged PLNet at 512 square with bounded line outputs."""
import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def prepare(source, dest):
    model = onnx.load(source)
    graph = model.graph
    outputs = {o.name: o for o in graph.output}
    if graph.input[0].name != "input" or not {"scores", "descriptors", "scores_line", "lines_adjusted"} <= outputs.keys():
        raise ValueError("Expected the merged AirSLAM PLNet model")
    for dim in graph.input[0].type.tensor_type.shape.dim[2:]:
        dim.dim_value = 512
    # Append zero candidates before TopK. Even a frame with zero detections has
    # valid gather indices, and no data-dependent allocator is needed at runtime.
    limit = 256
    for name, value in (("empty_scores", np.zeros(limit, np.float32)),
                        ("empty_lines", np.zeros((limit, 4), np.float32)),
                        ("max_lines", np.asarray([limit], np.int64))):
        graph.initializer.append(numpy_helper.from_array(value, name))
    graph.node.extend([
        helper.make_node("Concat", ["scores_line", "empty_scores"], ["padded_scores"], axis=0),
        helper.make_node("Concat", ["lines_adjusted", "empty_lines"], ["padded_lines"], axis=0),
        helper.make_node("TopK", ["padded_scores", "max_lines"], ["line_scores", "best_indices"], axis=0),
        helper.make_node("Gather", ["padded_lines", "best_indices"], ["lines"], axis=0)])
    del graph.output[:]
    graph.output.extend([outputs["scores"], outputs["descriptors"],
                         helper.make_tensor_value_info("line_scores", TensorProto.FLOAT, [limit]),
                         helper.make_tensor_value_info("lines", TensorProto.FLOAT, [limit, 4])])
    onnx.checker.check_model(model)
    onnx.save(model, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args()
    prepare(args.source, args.dest)
