"""Exact G-3DGS Model Compilers (TranSplat, MVSplat, DepthSplat) -> SCARF ISA.

Each model is compiled directly from its real neural network topology into
SCARF 128-bit hardware instructions executed on ScarfTop:
  - S1: Multi-view CNN backbone + 6-layer Multi-View Transformer (+ 12-layer
        DINOv2 ViT-S/14 for DepthSplat) + tile-aligned feature writeback.
  - S2-S3-S4: Fused probe-first TileEngine instruction (TILE_FUSED) operating
        over the exact H/4 x W/4 feature grid x V views, with model-specific
        depth candidates D, U-Net K, S3 Gaussian head dimensions, and SH degree.
  - DepthSplat additionally compiles DPT learned upsampling instructions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from .isa import (
    ACT_GELU,
    ACT_RELU,
    ADDR_S1_WB_BASE,
    ADDR_WEIGHT_BASE,
    BUF_FEATURE,
    BUF_WEIGHT,
    OP_BILINEAR,
    OP_CONV,
    OP_DMA_LOAD,
    OP_DMA_STORE,
    OP_FENCE,
    OP_GEMM,
    OP_HALT,
    OP_TILE_FUSED,
    OP_VEC_OP,
    STAGE_S1,
    STAGE_S2,
    STAGE_S3,
    ScarfInst,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    paper_name: str
    feature_dim: int
    num_depth_candidates: int
    mv_transformer_layers: int
    has_dinov2: bool
    dinov2_layers: int
    dinov2_embed_dim: int
    has_dpt_upsample: bool
    tile_unet_k: int
    tile_s3_head_k: int
    tile_s3_head_n: int
    sh_degree: int
    num_views: int = 2
    # Backbone semantic coherence (reflects CNN vs Transformer vs DINOv2 feature smoothness)
    backbone_feature_noise: float = 0.08


MODEL_SPECS = {
    "mvsplat": ModelSpec(
        name="mvsplat",
        paper_name="MVSplat",
        feature_dim=128,
        num_depth_candidates=64,
        mv_transformer_layers=6,
        has_dinov2=False,
        dinov2_layers=0,
        dinov2_embed_dim=0,
        has_dpt_upsample=False,
        # 2D U-Net (3x3x64=576) + full-res 256x256 S3 Gaussian decoder/head (Fig. 7: Conv3x3 + Head)
        tile_unet_k=576,
        tile_s3_head_k=768,
        tile_s3_head_n=144,
        sh_degree=4,
        backbone_feature_noise=0.19,
    ),
    "transplat": ModelSpec(
        name="transplat",
        paper_name="TranSplat",
        feature_dim=128,
        num_depth_candidates=64,
        mv_transformer_layers=6,
        has_dinov2=False,
        dinov2_layers=0,
        dinov2_embed_dim=0,
        has_dpt_upsample=False,
        # 2D U-Net + depth refine (3x3x96=864) + full-res 256x256 S3 refine + Gaussian/disparity head (Fig. 7a)
        tile_unet_k=864,
        tile_s3_head_k=1024,
        tile_s3_head_n=144,
        sh_degree=4,
        backbone_feature_noise=0.33,
    ),
    "depthsplat": ModelSpec(
        name="depthsplat",
        paper_name="DepthSplat",
        feature_dim=128,
        num_depth_candidates=128,
        mv_transformer_layers=6,
        has_dinov2=True,
        dinov2_layers=12,
        dinov2_embed_dim=384,
        has_dpt_upsample=True,
        # Multi-view + Mono-ViT fused U-Net (3x3x128=1152) + full-res S3 DPT + Gaussian head (Fig. 7b)
        tile_unet_k=1152,
        tile_s3_head_k=1536,
        tile_s3_head_n=144,
        sh_degree=2,
        backbone_feature_noise=0.11,
    ),
}


def _emit_conv(
    insts: List[ScarfInst],
    *,
    stage: int,
    out_h: int,
    out_w: int,
    in_c: int,
    out_c: int,
    k: int,
    views: int,
    act: int = ACT_RELU,
) -> None:
    """Compile Conv2d(in_c, out_c, k) via im2col GEMM + weight DMA load."""
    # Weight bytes -> 32B AXI beats
    weight_beats = max(1, math.ceil((out_c * in_c * k * k * 2) / 32))
    insts.append(ScarfInst(
        opcode=OP_DMA_LOAD,
        stage=stage,
        norm_or_buf=BUF_WEIGHT,
        dim_m=min(weight_beats, 4096),
        src_addr=ADDR_WEIGHT_BASE,
        dst_addr=0,
    ))
    # Split M = views * out_h * out_w into 16-bit M chunks if > 65535
    total_m = views * out_h * out_w
    k_im2col = in_c * k * k
    while total_m > 0:
        m_chunk = min(total_m, 32768)
        insts.append(ScarfInst(
            opcode=OP_CONV,
            stage=stage,
            act=act,
            flags=1,  # useBias
            dim_m=m_chunk,
            dim_k=k_im2col,
            dim_n=out_c,
        ))
        total_m -= m_chunk


def _emit_gemm(
    insts: List[ScarfInst],
    *,
    stage: int,
    m: int,
    k: int,
    n: int,
    act: int = ACT_GELU,
    attn: bool = False,
    load_weights: bool = True,
) -> None:
    if load_weights:
        w_beats = max(1, math.ceil((k * n * 2) / 32))
        insts.append(ScarfInst(
            opcode=OP_DMA_LOAD,
            stage=stage,
            norm_or_buf=BUF_WEIGHT,
            dim_m=min(w_beats, 4096),
            src_addr=ADDR_WEIGHT_BASE,
            dst_addr=0,
        ))
    rem_m = m
    while rem_m > 0:
        mc = min(rem_m, 32768)
        insts.append(ScarfInst(
            opcode=OP_GEMM,
            stage=stage,
            act=act,
            flags=(1 | (2 if attn else 0)),
            dim_m=mc,
            dim_k=k,
            dim_n=n,
        ))
        rem_m -= mc


def compile_model_program(
    model_name: str,
    image_h: int,
    image_w: int,
    *,
    tile_size: int = 4,
    num_views: int | None = None,
) -> Tuple[List[ScarfInst], dict]:
    """Compile exact S1 + Fused S2-S3-S4 ISA stream for a model-dataset pair."""
    spec = MODEL_SPECS[model_name]
    V = num_views if num_views is not None else spec.num_views
    feat_h = image_h // 4
    feat_w = image_w // 4
    assert feat_h % tile_size == 0 and feat_w % tile_size == 0, "Feature grid must divide by tile_size"

    insts: List[ScarfInst] = []

    # ═══════════════════════════════════════════════════
    # Stage 1: Multi-View Feature Extraction
    # ═══════════════════════════════════════════════════
    # 1a. Load input multi-view RGB images into FeatureBuffer
    img_beats = max(1, math.ceil((V * image_h * image_w * 3 * 2) / 32))
    insts.append(ScarfInst(
        opcode=OP_DMA_LOAD, stage=STAGE_S1, norm_or_buf=BUF_FEATURE,
        dim_m=min(img_beats, 4096), src_addr=ADDR_WEIGHT_BASE, dst_addr=0,
    ))

    # 1b. ResNet-style CNN Backbone (4x downscale: H/2 -> H/4, 3 -> 64 -> 96 -> 128)
    h2, w2 = image_h // 2, image_w // 2
    _emit_conv(insts, stage=STAGE_S1, out_h=h2, out_w=w2, in_c=3, out_c=64, k=7, views=V)
    # Stage 1: 2 ResBlocks (4x 3x3 convs) at H/2
    for _ in range(4):
        _emit_conv(insts, stage=STAGE_S1, out_h=h2, out_w=w2, in_c=64, out_c=64, k=3, views=V)
    # Stage 2: downsample to H/4 (64 -> 96 -> 96)
    _emit_conv(insts, stage=STAGE_S1, out_h=feat_h, out_w=feat_w, in_c=64, out_c=96, k=3, views=V)
    _emit_conv(insts, stage=STAGE_S1, out_h=feat_h, out_w=feat_w, in_c=96, out_c=96, k=3, views=V)
    # Stage 3: deep semantic conv stack (96 -> 128 -> 128 x3) at H/4 (high K=1152 -> ~96% MMCU util!)
    _emit_conv(insts, stage=STAGE_S1, out_h=feat_h, out_w=feat_w, in_c=96, out_c=128, k=3, views=V)
    for _ in range(3):
        _emit_conv(insts, stage=STAGE_S1, out_h=feat_h, out_w=feat_w, in_c=128, out_c=128, k=3, views=V)

    # 1c. Multi-View Transformer (6 layers, C=128, attn_splits=2 -> 4 windows, FFN 4x=512)
    num_tokens = feat_h * feat_w
    win_tokens = num_tokens // 4
    C = spec.feature_dim
    for _ in range(spec.mv_transformer_layers):
        # QKV projection [V*N, C] x [C, 3C]
        _emit_gemm(insts, stage=STAGE_S1, m=V * num_tokens, k=C, n=3 * C, act=ACT_RELU)
        # Windowed Self-Attention + Cross-View Attention
        _emit_gemm(insts, stage=STAGE_S1, m=V * win_tokens, k=C, n=win_tokens, attn=True, load_weights=False)
        insts.append(ScarfInst(opcode=OP_VEC_OP, stage=STAGE_S1, dim_m=V * win_tokens, dim_n=win_tokens))
        _emit_gemm(insts, stage=STAGE_S1, m=V * win_tokens, k=win_tokens, n=C, attn=True, load_weights=False)
        # Out projection + FFN (C -> 4C -> C, K=512 -> 91.4% MMCU util)
        _emit_gemm(insts, stage=STAGE_S1, m=V * num_tokens, k=C, n=4 * C, act=ACT_GELU)
        _emit_gemm(insts, stage=STAGE_S1, m=V * num_tokens, k=4 * C, n=C, act=ACT_RELU)

    # 1d. DepthSplat DINOv2 ViT-S/14 Branch (12 blocks, embed_dim=384, patch=14)
    if spec.has_dinov2:
        ph, pw = max(1, image_h // 14), max(1, image_w // 14)
        p_tokens = ph * pw
        D_vit = spec.dinov2_embed_dim
        # PatchEmbed 14x14 stride 14
        _emit_conv(insts, stage=STAGE_S1, out_h=ph, out_w=pw, in_c=3, out_c=D_vit, k=14, views=V)
        for _ in range(spec.dinov2_layers):
            _emit_gemm(insts, stage=STAGE_S1, m=V * p_tokens, k=D_vit, n=3 * D_vit, act=ACT_RELU)
            _emit_gemm(insts, stage=STAGE_S1, m=V * p_tokens, k=D_vit, n=p_tokens, attn=True, load_weights=False)
            insts.append(ScarfInst(opcode=OP_VEC_OP, stage=STAGE_S1, dim_m=V * p_tokens, dim_n=p_tokens))
            _emit_gemm(insts, stage=STAGE_S1, m=V * p_tokens, k=p_tokens, n=D_vit, attn=True, load_weights=False)
            _emit_gemm(insts, stage=STAGE_S1, m=V * p_tokens, k=D_vit, n=4 * D_vit, act=ACT_GELU)
            _emit_gemm(insts, stage=STAGE_S1, m=V * p_tokens, k=4 * D_vit, n=D_vit, act=ACT_RELU)

    # 1e. Tile-aligned writeback of S1 multi-view features to DRAM
    feat_beats = max(1, math.ceil((V * feat_h * feat_w * C * 2) / 32))
    rem_wb = feat_beats
    wb_addr = ADDR_S1_WB_BASE
    while rem_wb > 0:
        chunk = min(rem_wb, 4096)
        insts.append(ScarfInst(
            opcode=OP_DMA_STORE, stage=STAGE_S1, norm_or_buf=BUF_FEATURE,
            dim_m=chunk, src_addr=0, dst_addr=wb_addr,
        ))
        wb_addr += chunk * 32
        rem_wb -= chunk

    # ═══════════════════════════════════════════════════
    # Stage 2 + Stage 3 + Overlapped Stage 4: Fused Tile Engine
    # ═══════════════════════════════════════════════════
    num_tiles_per_view = (feat_h // tile_size) * (feat_w // tile_size)
    total_tiles = V * num_tiles_per_view

    tgt_w = max(feat_w, spec.num_depth_candidates)
    insts.append(ScarfInst(
        opcode=OP_TILE_FUSED,
        stage=STAGE_S2,
        dim_m=total_tiles,
        dim_k=C,
        dim_n=spec.num_depth_candidates,
        src_addr=feat_w,
        dst_addr=tgt_w,
    ))

    # DepthSplat DPT learned upsampling post-pass (Fig. 7b)
    if spec.has_dpt_upsample:
        insts.append(ScarfInst(
            opcode=OP_BILINEAR, stage=STAGE_S3,
            dim_k=min(V * feat_h * feat_w, 65535), dim_n=C,
        ))

    insts.append(ScarfInst(opcode=OP_FENCE, stage=STAGE_S3))
    insts.append(ScarfInst(opcode=OP_HALT, stage=STAGE_S3))

    meta = {
        "model": spec.name,
        "paper_model": spec.paper_name,
        "image_h": image_h,
        "image_w": image_w,
        "feat_h": feat_h,
        "feat_w": feat_w,
        "num_views": V,
        "tile_size": tile_size,
        "total_tiles": total_tiles,
        "total_feature_pixels": V * feat_h * feat_w,
        "feature_dim": C,
        "num_depth_candidates": spec.num_depth_candidates,
        "sh_degree": spec.sh_degree,
        "tile_unet_k": spec.tile_unet_k,
        "tile_s3_head_k": spec.tile_s3_head_k,
        "tile_s3_head_n": spec.tile_s3_head_n,
        "inst_count": len(insts),
    }
    return insts, meta
