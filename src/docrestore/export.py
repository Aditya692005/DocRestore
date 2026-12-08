"""Export a trained Keras model to ONNX (and optionally an int8-quantized copy).

ONNX lets the API serve the model with onnxruntime: a ~15 MB runtime instead of ~500 MB of
TensorFlow, which keeps the Docker image small and starts fast on free CPU hosting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import PATCH


def _float32_policies(cfg):
    """Replace every mixed-precision dtype policy in a Keras config with float32."""
    if isinstance(cfg, dict):
        if cfg.get("class_name") == "DTypePolicy" and "float16" in str(cfg.get("config", {}).get("name", "")):
            return {**cfg, "config": {**cfg["config"], "name": "float32"}}
        return {k: _float32_policies(v) for k, v in cfg.items()}
    if isinstance(cfg, list):
        return [_float32_policies(v) for v in cfg]
    return cfg


def to_float32(model):
    """A copy of a mixed-precision model that computes in float32.

    Mixed-precision training keeps the weights in float32 but computes in float16. Exporting that
    graph as-is gives float16 ops, which are slower and less accurate on CPU. Rebuilding the same
    architecture in float32 and copying the weights avoids both.
    """
    import tensorflow as tf

    if not any("float16" in str(getattr(l, "dtype_policy", "")) for l in model.layers):
        return model
    clone = tf.keras.Model.from_config(_float32_policies(model.get_config()))
    clone.set_weights(model.get_weights())
    return clone


def export_onnx(keras_path: str | Path, onnx_path: str | Path, quantize: bool = False, check: bool = True) -> Path:
    import onnx
    import tensorflow as tf
    import tf2onnx

    model = tf.keras.models.load_model(str(keras_path), compile=False)
    original = model
    model = to_float32(model)
    if model is not original:
        x = np.random.default_rng(1).random((8, PATCH, PATCH, 1), dtype=np.float32)
        diff = np.abs(original(x, training=False).numpy() - model(x, training=False).numpy()).max()
        print(f"Converted mixed-precision model to float32 (max change {diff:.2e})")
    spec = (tf.TensorSpec((None, PATCH, PATCH, 1), tf.float32, name="image"),)

    @tf.function(input_signature=spec)
    def serve(image):
        return model(image, training=False)

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    proto, _ = tf2onnx.convert.from_function(serve, input_signature=spec, opset=17)
    onnx.save(proto, str(onnx_path))
    print(f"Saved {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    if check:
        import onnxruntime as ort

        x = np.random.default_rng(0).random((4, PATCH, PATCH, 1), dtype=np.float32)
        ref = model(x, training=False).numpy()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        print(f"  max |keras - onnx| = {np.abs(ref - out).max():.2e}")

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = onnx_path.with_name(onnx_path.stem + ".int8.onnx")
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
        print(f"Saved {q_path} ({q_path.stat().st_size / 1e6:.1f} MB)")
    return onnx_path
