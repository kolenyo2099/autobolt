"""Makes the two halves of StreetCLIP that the page downloads: vision_q4.onnx (167 MB) and text_q4.onnx (96 MB).

    uv run --python 3.12 --with numpy --with onnx --with onnxruntime --with onnx-ir --with huggingface_hub \
        python scripts/prepare_models.py <output folder>

Takes the full model apart and stores its weights with 4 bits each. The results are at
huggingface.co/kolenyo/autobolt-models, which is where the page gets them. EXPERIMENT_LOG.md says how they were chosen.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from huggingface_hub import hf_hub_download
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import matmul_nbits_quantizer, quant_utils

REPO = "onnx-community/StreetCLIP-ONNX"


def quantize_token_embedding_uint8(model_path: Path, out_path: Path) -> None:
    """Replace FP32 [49408, 768] token_embedding.weight with per-row uint8 + scale + zero_point."""
    model = onnx.load(str(model_path))
    target_init_name = "text_model.embeddings.token_embedding.weight"
    target_init = None
    for init in model.graph.initializer:
        if init.name == target_init_name:
            target_init = init
            break
    if target_init is None:
        raise RuntimeError(f"Could not find {target_init_name} in text graph")

    w = numpy_helper.to_array(target_init).astype(np.float32)  # [49408, 768]
    w_min = w.min(axis=1, keepdims=True)
    w_max = w.max(axis=1, keepdims=True)
    scale = np.maximum((w_max - w_min) / 255.0, 1e-8).astype(np.float32)
    zp_float = np.round(-w_min / scale).clip(0, 255).astype(np.float32)
    w_q = np.round(w / scale + zp_float).clip(0, 255).astype(np.uint8)

    # Remove original huge FP32 initializer
    model.graph.initializer.remove(target_init)

    q_name = "text_model.embeddings.token_embedding.weight_u8"
    scale_name = "text_model.embeddings.token_embedding.scale"
    zp_name = "text_model.embeddings.token_embedding.zp"

    model.graph.initializer.extend(
        [
            numpy_helper.from_array(w_q, name=q_name),
            numpy_helper.from_array(scale, name=scale_name),
            numpy_helper.from_array(zp_float, name=zp_name),
        ]
    )

    gather_idx = None
    gather_node = None
    for idx, node in enumerate(model.graph.node):
        if node.op_type == "Gather" and target_init_name in node.input:
            gather_idx = idx
            gather_node = node
            break
    if gather_node is None or gather_idx is None:
        raise RuntimeError("Could not find token embedding Gather node")

    ids_input = gather_node.input[1]
    orig_output = gather_node.output[0]
    axis = 0
    for attr in gather_node.attribute:
        if attr.name == "axis":
            axis = attr.i

    n_gather_q = helper.make_node(
        "Gather", [q_name, ids_input], ["tok_emb_q_gathered"], name="TokEmbGatherU8", axis=axis
    )
    n_cast = helper.make_node(
        "Cast", ["tok_emb_q_gathered"], ["tok_emb_f32"], name="TokEmbCastF32", to=TensorProto.FLOAT
    )
    n_gather_zp = helper.make_node(
        "Gather", [zp_name, ids_input], ["tok_emb_zp_gathered"], name="TokEmbGatherZP", axis=axis
    )
    n_sub = helper.make_node(
        "Sub", ["tok_emb_f32", "tok_emb_zp_gathered"], ["tok_emb_shifted"], name="TokEmbSubZP"
    )
    n_gather_scale = helper.make_node(
        "Gather", [scale_name, ids_input], ["tok_emb_scale_gathered"], name="TokEmbGatherScale", axis=axis
    )
    n_mul = helper.make_node(
        "Mul", ["tok_emb_shifted", "tok_emb_scale_gathered"], [orig_output], name="TokEmbMulScale"
    )

    model.graph.node.remove(gather_node)
    for offset, new_node in enumerate(
        [n_gather_q, n_cast, n_gather_zp, n_sub, n_gather_scale, n_mul]
    ):
        model.graph.node.insert(gather_idx + offset, new_node)

    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def quantize_matmul_4bit(
    src_path: Path,
    dst_path: Path,
    block_size: int,
    is_symmetric: bool = True,
    nodes_to_exclude: list[str] | None = None,
) -> None:
    config = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
        block_size=block_size,
        is_symmetric=is_symmetric,
        accuracy_level=4,
        quant_format=quant_utils.QuantFormat.QOperator,
        op_types_to_quantize=("MatMul",),
        bits=4,
    )
    model = quant_utils.load_model_with_shape_infer(src_path)
    quantizer = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model=model,
        algo_config=config,
        nodes_to_exclude=nodes_to_exclude,
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(dst_path))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    full = hf_hub_download(REPO, "onnx/model.onnx")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(hf_hub_download(REPO, name), out / name)
    vision, text, small = out / "vision_fp32.onnx", out / "text_fp32.onnx", out / "text_u8.onnx"
    onnx.utils.extract_model(full, str(vision), ["pixel_values"], ["image_embeds"])
    onnx.utils.extract_model(full, str(text), ["input_ids", "attention_mask"], ["text_embeds"])
    quantize_matmul_4bit(vision, out / "vision_q4.onnx", block_size=128)
    quantize_token_embedding_uint8(text, small)
    quantize_matmul_4bit(small, out / "text_q4.onnx", block_size=32, is_symmetric=False, nodes_to_exclude=["/text_projection/MatMul"])
    for f in (vision, text, small):
        f.unlink()
    for f in sorted(out.glob("*.onnx")):
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
