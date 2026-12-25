# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from dataclasses import dataclass, field, replace

from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheTensor,
)

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs, get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    AscendSlidingWindowMLASpec,
)


@dataclass(frozen=True, kw_only=True)
class Glm54WindowCacheSpec(AscendSlidingWindowMLASpec):
    model_version: str = "glm54"
    kv_lora_rank: int
    qk_rope_head_dim: int
    contiguous_cache_components: bool = True
    max_tp_shards: int | None = 1
    uses_packed_sfa_main_cache: bool = False
    source_layer_index: int | None = field(default=None, compare=False)


def is_glm54_cache_groups(groups):
    """Identify the native GLM-5.4 layout, whose windows can alias MLA slots."""
    if any(group.role is KVCacheGroupRole.HISPARSE_INDEXER for group in groups):
        return False
    return any(
        isinstance(spec, Glm54WindowCacheSpec) for group in groups for spec in get_group_layer_layouts(group).values()
    )


def glm54_cache_groups(config, specs):
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("GLM-5.4 requires the hybrid KV cache manager")
    main = sorted(
        (name for name, spec in specs.items() if isinstance(spec, AscendMLAAttentionSpec)), key=extract_layer_index
    )
    indexers = sorted(
        (name for name, spec in specs.items() if isinstance(spec, AscendSFAIndexerCacheSpec)), key=extract_layer_index
    )
    window = sorted(
        (name for name, spec in specs.items() if isinstance(spec, Glm54WindowCacheSpec)), key=extract_layer_index
    )
    if not main or not window or len(main) + len(indexers) + len(window) != len(specs):
        raise ValueError("Unexpected GLM-5.4 cache roles")
    if len({spec.block_size for spec in specs.values()}) != 1:
        raise ValueError("GLM-5.4 cache owners must share one logical block size")
    specs.update((name, replace(spec, page_size_padded=None)) for name, spec in list(specs.items()))
    owners = {extract_layer_index(name) for name in main}
    for name in indexers:
        if extract_layer_index(name) not in owners:
            raise ValueError(f"Indexer has no physical attention owner: {name}")
    windows = defaultdict(list)
    for name in window:
        source_index = specs[name].source_layer_index
        if (extract_layer_index(name) if source_index is None else source_index) not in owners:
            raise ValueError(f"Loop cache has no physical attention owner: {name}")
        windows[specs[name].sliding_window].append(name)
    names = [main + indexers, *(windows[size] for size in sorted(windows))]
    groups = []
    for group_names in names:
        uniform = UniformTypeKVCacheSpecs.from_specs({name: specs[name] for name in group_names})
        if uniform is None:
            raise ValueError("GLM-5.4 group members must have identical block ownership")
        groups.append(KVCacheGroupSpec(group_names, uniform))
    return groups


def glm54_cache_slots(groups):
    slots = defaultdict(list)
    for group in groups:
        owner_counts = defaultdict(int)
        for name, spec in get_group_layer_layouts(group).items():
            role = "indexer" if isinstance(spec, AscendSFAIndexerCacheSpec) else "mla"
            source_index = getattr(spec, "source_layer_index", None)
            owner = extract_layer_index(name) if source_index is None else source_index
            key = (role, spec.page_size_bytes, owner)
            # Different cycles in one group use the same block IDs and need
            # independent storage even when they share a physical layer.
            ordinal = owner_counts[key]
            owner_counts[key] += 1
            slots[(*key, ordinal)].append(name)
    return slots


def glm54_pool_bytes(groups):
    return sum(page_bytes for _, page_bytes, _, _ in glm54_cache_slots(groups))


def glm54_cache_config(config, groups, num_blocks):
    slots = glm54_cache_slots(groups)
    tensors = [
        KVCacheTensor(size=num_blocks * page_bytes, layers=names, block_stride=page_bytes, layer_stride=0)
        for (_, page_bytes, _, _), names in slots.items()
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
    )


def allocate_glm54_cache(cache_config: KVCacheConfig, runtime_groups, allocate, create_views):
    """Use one dense allocation per slot, with identical planes for each alias."""
    layouts = {}
    for group, kernel_block_size in runtime_groups:
        layout = group.backend.get_runtime_shapes_and_dtypes(
            group.kv_cache_spec, cache_config.num_blocks, kernel_block_size=kernel_block_size
        )
        layouts.update(dict.fromkeys(group.layer_names, layout))

    result = {}
    for tensor in cache_config.kv_cache_tensors:
        shapes, dtypes = layouts[tensor.layers[0]]
        if any(layouts[name] != (shapes, dtypes) for name in tensor.layers[1:]):
            raise ValueError("GLM-5.4 shared cache layers require matching component layouts")
        # A replanned descriptor's size can include the entire pool.
        raw = allocate(cache_config.num_blocks * tensor.block_stride)
        views = create_views(raw, shapes, dtypes)
        for name in tensor.layers:
            result[name] = views
    return result
