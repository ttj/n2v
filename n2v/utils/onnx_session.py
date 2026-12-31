"""Opens the onnxruntime session of an ONNX file."""

import onnxruntime as ort


def open_session(source, options: ort.SessionOptions) -> ort.InferenceSession:
    """The onnxruntime session (CPU) of a file, given by its path or content.

    The optimizations of onnxruntime can merge nodes into one that it does
    not have for the type of the tensors: x * sigmoid(x) becomes QuickGelu,
    which has no 64-bit version. Such a file opens without them, and each
    node is then computed as the file names it.

    Raises:
        Exception: Whatever onnxruntime raises for the first try, when the
            file does not open without the optimizations either.
    """
    try:
        return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
    except Exception as first:  # noqa: BLE001 — onnxruntime raises classes of its own
        level = options.graph_optimization_level
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        try:
            return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
        except Exception:  # noqa: BLE001
            raise first from None
        finally:
            options.graph_optimization_level = level
