# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import torch
from transformers import PretrainedConfig
from vllm.config import CUDAGraphMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.transformers_utils.model_arch_config_convertor import ModelArchConfigConvertorBase

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.models.glm54.layout import Glm54Layout, expand_glm54_config, map_quantization_layers


def _validate_loop_config(config) -> Glm54Layout:
    layout = Glm54Layout.from_config(config)
    coda = getattr(config, "loop_coda_layers", None)
    if type(coda) is not int or layout.first_loop_end + coda != layout.physical_layers:
        raise ValueError("GLM-5.4 physical layers must equal prelude + loop + coda")
    window = getattr(config, "loop_swa_window", None)
    if type(window) is not int or window <= 0:
        raise ValueError("GLM-5.4 requires a positive integer window size")
    return layout


class Glm54TextConfig(PretrainedConfig):
    model_type = "glm_loop_text"
    base_config_key = "text_config"
    ignore_keys_at_rope_validation = {"mrope_section"}
    ascend_kv_cache_config_builder_cls = "vllm_ascend.models.glm54.cache_config.Glm54KVCacheConfigBuilder"

    @staticmethod
    def get_ascend_mla_backends():
        from vllm_ascend.models.glm54.attention import Glm54IndexerBackend, Glm54SFABackend

        return Glm54SFABackend, Glm54IndexerBackend

    def get_modelslim_mapper(self):
        from vllm_ascend.models.glm54.quantization import Glm54ModelSlimMapper

        return Glm54ModelSlimMapper(layout=Glm54Layout.from_config(self))

    def __init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        kwargs.setdefault("position_embedding_type", "mrope-interleave")
        kwargs.setdefault("rope_interleave", True)
        kwargs.setdefault("indexer_rope_interleave", True)
        kwargs.setdefault("scoring_func", "sigmoid")
        kwargs.setdefault("topk_method", "noaux_tc")
        kwargs.setdefault("moe_router_dtype", "float32")
        if kwargs.get("rope_parameters") is None and kwargs.get("rope_scaling") is None:
            kwargs["rope_parameters"] = {"rope_type": "default", "rope_theta": 1_000_000, "mrope_section": [8, 12, 12]}
        super().__init__(**kwargs)
        if hasattr(self, "num_hidden_layers"):
            physical_layers = getattr(self, "loop_physical_num_hidden_layers", self.num_hidden_layers)
            if getattr(self, "indexer_types", None) is None:
                self.indexer_types = ["full"] * physical_layers
            if (
                len(self.indexer_types) != physical_layers
                or not self.indexer_types
                or self.indexer_types[0] != "full"
                or any(kind not in ("full", "shared") for kind in self.indexer_types)
            ):
                raise ValueError(
                    "GLM-5.4 requires one full/shared indexer entry per physical layer, starting with full"
                )
            self.index_topk_pattern = "".join("F" if kind == "full" else "S" for kind in self.indexer_types)
            mlp_types = getattr(self, "mlp_layer_types", None)
            if mlp_types is not None:
                dense = next((i for i, kind in enumerate(mlp_types) if kind != "dense"), len(mlp_types))
                if list(mlp_types) != ["dense"] * dense + ["sparse"] * (physical_layers - dense):
                    raise ValueError("GLM-5.4 requires a dense prefix followed by MoE layers")
                if dense > getattr(self, "loop_prelude_layers", physical_layers):
                    raise ValueError("GLM-5.4 requires the shared loop region to follow the dense prefix")
                self.first_k_dense_replace = dense


class Glm54VisionConfig(PretrainedConfig):
    model_type = "glm_loop_vision"
    base_config_key = "vision_config"
    attribute_map = {"num_attention_heads": "num_heads"}

    def __init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        kwargs.setdefault("rms_norm_eps", 1e-5)
        super().__init__(**kwargs)


class Glm54Config(PretrainedConfig):
    model_type = "glm_loop"
    sub_configs = {"text_config": Glm54TextConfig, "vision_config": Glm54VisionConfig}

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = (
            Glm54TextConfig(**(text_config or {}))
            if text_config is None or isinstance(text_config, dict)
            else text_config
        )
        # Core HiSparse validation and sparse metadata read the outer config.
        if hasattr(self.text_config, "index_topk"):
            self.index_topk = self.text_config.index_topk
        self.vision_config = (
            Glm54VisionConfig(**(vision_config or {}))
            if vision_config is None or isinstance(vision_config, dict)
            else vision_config
        )


class Glm54Architecture(ModelArchConfigConvertorBase):
    def is_deepseek_mla(self):
        return True


def _map_quantization_config(quant, language_prefix):
    quant = deepcopy(quant)
    block = quant.get("weight_block_size")
    if quant.get("quant_method") == "mxfp8" and block is not None and list(block) != [1, 32]:
        raise ValueError("GLM-5.4 MXFP8 requires weight_block_size [1, 32]")
    for key in ("modules_to_not_convert", "ignored_layers"):
        if key in quant:
            names = []
            for name in quant[key]:
                for source in ("model.language_model.", "language_model.model."):
                    if name.startswith(source):
                        name = language_prefix + name[len(source) :]
                        break
                names.append(name.replace(".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."))
            quant[key] = names
    if quant.get("quant_method") == "mxfp8" and not quant.get("ignored_layers") and quant.get("modules_to_not_convert"):
        quant["ignored_layers"] = [*quant["modules_to_not_convert"], "lm_head", "*.head"]
    return quant


class Glm54ModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        text = model_config.hf_text_config
        layout = _validate_loop_config(text)
        already_expanded = hasattr(text, "loop_physical_num_hidden_layers")
        expand_glm54_config(text, layout)
        prefix = "language_model.model." if model_config.hf_config is not text else "model."
        for config in (model_config.hf_config, text):
            quant = getattr(config, "quantization_config", None)
            if isinstance(quant, dict):
                if config is not text and not already_expanded:
                    quant = map_quantization_layers(quant, layout, expand=True)
                config.quantization_config = _map_quantization_config(quant, prefix)
        model_config.model_arch_config = model_config.get_model_arch_config()

    @staticmethod
    def verify_and_update_config(vllm_config):
        validate_glm54_config(vllm_config)


def validate_glm54_config(vllm_config):
    model = vllm_config.model_config
    config = getattr(model, "hf_text_config", model.hf_config)
    layout = _validate_loop_config(config)
    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size != 1:
        raise ValueError("GLM-5.4 currently requires PP=1")
    if (
        getattr(config, "position_embedding_type", "mrope-interleave") != "mrope-interleave"
        or not getattr(config, "rope_interleave", True)
        or not getattr(config, "indexer_rope_interleave", True)
    ):
        raise ValueError("GLM-5.4 requires interleaved MRoPE for attention and indexers")
    if config.num_attention_heads % parallel.tensor_parallel_size:
        raise ValueError("GLM-5.4 attention heads must be divisible by TP size")
    if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("GLM-5.4 supports eager and FULL_DECODE_ONLY execution")
    quant = vllm_config.quant_config
    supported_quantization = ("fp8", "mxfp8", "modelopt_mxfp8", "ascend")
    if quant is not None and getattr(quant, "get_name", lambda: "")() not in supported_quantization:
        raise ValueError("GLM-5.4 supports native FP8/MXFP8 or Ascend quantization")
    cache_dtype = vllm_config.cache_config.cache_dtype
    if cache_dtype not in ("auto", "bfloat16", "fp8", "int8"):
        raise ValueError("GLM-5.4 two-bank attention supports BF16, FP8 and INT8 KV")
    if cache_dtype == "int8":
        if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD:
            raise ValueError("GLM-5.4 INT8 KV requires the standard device adaptor")
        if (config.kv_lora_rank, config.qk_rope_head_dim) != (512, 64):
            raise ValueError("GLM-5.4 INT8 KV requires latent512/RoPE64")
    if model.dtype != torch.bfloat16 or not config.q_lora_rank or not config.qk_rope_head_dim:
        raise ValueError("GLM-5.4 requires BF16 with Q-LoRA and RoPE")
    if vllm_config.speculative_config is not None:
        raise ValueError("GLM-5.4 text generation does not support speculative decoding")
    if vllm_config.kv_transfer_config is not None:
        raise ValueError("GLM-5.4 text generation requires colocated KV cache")
    if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None:
        raise ValueError("GLM-5.4 text generation does not support HiSparse")
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        raise ValueError("GLM-5.4 text generation requires PCP=1 and DCP=1")
    if getattr(parallel, "enable_eplb", False):
        raise ValueError("GLM-5.4 text generation does not support dynamic EPLB")
    if getattr(parallel, "enable_dbo", False):
        raise ValueError("GLM-5.4 does not support DBO")
    if getattr(config, "llama_4_scaling", None) is not None:
        raise ValueError("GLM-5.4 does not support llama_4_scaling")
    return layout
