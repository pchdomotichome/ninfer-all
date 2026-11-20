"""A Qwen3.6-35B-A3B GGUF release re-quantised to the artifact's own formats.

Sibling of `qwen3_6_35b_a3b_gguf` that deliberately does NOT keep the ggml
blocks: it reads every tensor's dequantised values and lets `grouped_absmax`
quantise them to q4_g64/q5_g64/q6_g64/q8_g32, the formats the upstream runtime
reads. The fork's native block banks are refused there
("SparseMoe native bank formats are unsupported"), and the release this recipe
targets (Tiel-Coder) exists only as a GGUF, so a dequantise/re-quantise pass is
the only way to run it without the fork.

The formats follow upstream's `qwen3_6_35b_a3b`: Q8 for the dense weights, Q6
for the output head and for layers 34/38/39's expert downs, Q5 for the other
expert downs and Q4 for gate/up.
"""
from __future__ import annotations

from tools.convert.gguf_blocks_moe import expert_count, text_sources, validate, _vision_source  # noqa: F401
from tools.convert.methods import cast_direct, grouped_absmax
from tools.convert.official_recipes import Q4, Q5, Q6, Q8
from tools.convert.sources.gguf import GGUFFile

QUANTIZED = (Q4, Q5, Q6, Q8)


def _format_of(name: str) -> str:
    if name == "text/token_embedding":
        return Q8
    if name == "text/output_head":
        return Q6
    if "/moe/experts/" in name:
        layer = int(name.split("/")[2])
        if name.endswith("/down"):
            return Q6 if layer in (34, 38, 39) else Q5
        return Q4
    return Q8


def tiel_std(model, recipe, sources):
    gguf = sources.get("gguf")
    if not isinstance(gguf, GGUFFile):
        raise ValueError("--source gguf must name the model's .gguf file")
    validate(gguf)
    mtp = "mtp" in model.components
    for name, (source, _encoded) in text_sources(gguf, mtp=mtp).items():
        parameter = model.parameters.get(name)
        if parameter is None:
            raise ValueError(f"the GGUF has a tensor the model does not name: {name}")
        # The SparseMoe runtime requires the router bank in BF16 (weight_input.cpp's
        # router_bank check) and the GDN control projections are read as values, so these keep
        # their own type exactly as upstream's qwen3_6_35b_a3b recipe skips them.
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection", "/moe/router", "/moe/shared_score")
        ):
            recipe.assign(name, format=parameter.direct_format, method=cast_direct,
                          source=source)
            continue
        fmt = _format_of(name)
        recipe.assign(name, format=fmt,
                      method=grouped_absmax if fmt in QUANTIZED else cast_direct,
                      source=source)
    if "vision" in model.components:
        vision = _vision_source(model, sources)
        for name, parameter in model.parameters.items():
            if name.startswith("vision/"):
                recipe.assign(name, format=parameter.direct_format, method=cast_direct,
                              source=model.source(name, vision))
