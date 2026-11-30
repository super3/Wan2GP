# SPDX-License-Identifier: Apache-2.0
"""Ulysses sequence parallelism (USP) for MiniMax H3 — multi-GPU denoise.

Prototype, deliberately additive: nothing here runs unless :func:`activate`
is called (before the model loads). Pure ``torch.distributed`` — no xfuser,
no ray. The method mirrors komikndr/raylight's ComfyUI port of this model:

- ``MiniMaxH3Model.forward`` shards the packed text+video+audio token
  sequence contiguously across ranks right after it is assembled, and
  recomputes the AdaLN modulation segments for the shard (they are
  ``(start, stop, row)`` runs over global token indices);
- inside every DiT block's attention, an all-to-all trades the sequence
  axis for the head axis — each rank then holds the FULL sequence for
  ``heads / world_size`` heads — plain ``pay_attention`` runs unchanged,
  and a second all-to-all trades back (Ulysses attention). 56 heads and
  contiguous uneven shards mean no padding is ever needed:
  ``torch.distributed.all_to_all`` takes ragged tensor lists. A block's
  attention reaches ``pay_attention`` by one of two routes, and both are
  hooked: with split q/k/v projections (``qkv_splitting``, the default)
  through ``shared.attention_kit.qkv_attention``, which takes the Ulysses
  exchange as its ``attention_fn``; with the fused ``qkv_proj`` (the "Lower
  RAM" config, GGUF) through transformer.py's ``pay_attention``;
- after the block loop the shards are all-gathered, so the final layer and
  everything downstream is identical on every rank.

FastH3's VSA (video sparse attention, ``vsa/attention.py``) runs under USP
through the same exchange: ``VSAAttention.__call__`` is wrapped so q/k/v and
its trained gate are traded to the full sequence for ``heads / world_size``
heads, VSA runs UNCHANGED, and its output is traded back. That is exact
because (1) the tile layout is planned by ``begin_forward`` over the global
packed sequence, before sharding, and after the all-to-all each rank holds
exactly that sequence in global row order (no padding: shards are ragged);
(2) everything VSA computes is per head -- tile means, pooled scores, the
per-region top-k, the coarse softmax, the INT8 / FP8 scales and key means,
the gated scatter -- so a head subset gives those heads' single-GPU result
(single-GPU H3 already runs VSA by groups of 7 heads). Its reductions over
rows (key means, FP8 V ranges, pooling) need the full sequence, which the
exchange provides. ``runpod_worker/scripts/test_usp_vsa_cpu.py`` checks all
of it bit for bit on CPU; ``test_usp_drift.py`` pins ``vsa/attention.py``.

Every rank runs the ENTIRE pipeline (text encode, VAE, sampling loop)
redundantly and deterministically — initial latents come from a CPU
generator seeded by the task seed, so ranks stay in lockstep without a
command channel. Rank 0's outputs are the ones to keep.

Not supported under USP (assert loudly rather than silently corrupt):
- Sol and Veda sparse attention, and VDN hybrid attention: they plan their
  work over the global sequence / video grid inside the attention call; run
  ``--attention sdpa`` or ``sage2`` on a standard H3 variant (or VSA on FastH3).
- ``skip_steps_cache`` variants (Spectrum / FirstBlockCache): their
  full-sequence signatures diverge per shard.
- ControlNet-Union control streams (``payload["control_rows"]``): the control
  stream and its skip row ranges are full-sequence.
- CUDA graphs of the DiT blocks: collectives run inside every block, so
  :func:`activate` registers an mmgp graph gate that keeps the blocks eager.

Launch each rank as its own process (``torchrun --nproc-per-node=N`` or
manual env: RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT / LOCAL_RANK),
call ``activate()`` before the model loads, then generate as usual.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

__all__ = ["activate", "deactivate", "is_active", "rank", "world_size"]


class _State:
    enabled = False
    rank = 0
    world = 1
    bounds: list[int] | None = None  # per-forward shard bounds, len world+1
    checked_forward = False
    # Set by the WanGP plugin (sync.py): a lockstep gate the DiT forward passes through
    # before its first collective. None under torchrun / the benchmarks, where every rank
    # runs the same script and nothing can abort one rank alone.
    sync = None


_S = _State()


def is_active() -> bool:
    return _S.enabled and _S.world > 1


def rank() -> int:
    return _S.rank


def world_size() -> int:
    return _S.world


# ---------------------------------------------------------------------------
# Collectives. All operate on the shapes this model actually uses:
# hidden [seq, C]; q/k/v [1, seq, H, D].
# ---------------------------------------------------------------------------


def _shard_bounds(seq_len: int, world: int) -> list[int]:
    """Contiguous near-equal split; first ``seq_len % world`` shards get +1."""
    base, extra = divmod(seq_len, world)
    bounds = [0]
    for r in range(world):
        bounds.append(bounds[-1] + base + (1 if r < extra else 0))
    return bounds


def _shard_segments(segments, lo: int, hi: int):
    """Intersect the global (start, stop, row) runs with [lo, hi), shift by -lo."""
    out = []
    for start, stop, row in segments:
        s, e = max(start, lo), min(stop, hi)
        if s < e:
            out.append((s - lo, e - lo, row))
    return out


def _seq_to_heads(tensor: torch.Tensor, bounds: list[int]) -> torch.Tensor:
    """[1, shard, H, D] -> [1, S, H/world, D] (full sequence, head subset).

    ``all_to_all_single`` with explicit split sizes (alltoallv) — the list form
    of ``all_to_all`` requires uniform shapes on gloo, and shards are uneven."""
    world = _S.world
    t = tensor.squeeze(0)
    shard, heads, dim = t.shape
    hpr = heads // world
    # Destination-major send buffer: head-group g goes to rank g.
    send = t.view(shard, world, hpr, dim).permute(1, 0, 2, 3).contiguous().view(-1)
    out_splits = [(bounds[j + 1] - bounds[j]) * hpr * dim for j in range(world)]
    in_splits = [shard * hpr * dim] * world
    recv = torch.empty(sum(out_splits), dtype=t.dtype, device=t.device)
    dist.all_to_all_single(recv, send, output_split_sizes=out_splits, input_split_sizes=in_splits)
    pieces, offset = [], 0
    for j in range(world):
        rows = bounds[j + 1] - bounds[j]
        pieces.append(recv[offset:offset + rows * hpr * dim].view(rows, hpr, dim))
        offset += rows * hpr * dim
    return torch.cat(pieces, dim=0).unsqueeze(0)


def _heads_to_seq(tensor: torch.Tensor, bounds: list[int]) -> torch.Tensor:
    """[1, S, H/world, D] -> [1, shard, H, D] (own shard, all heads)."""
    world, r = _S.world, _S.rank
    t = tensor.squeeze(0)
    hpr, dim = t.shape[1], t.shape[2]
    shard = bounds[r + 1] - bounds[r]
    # Sequence-major already means rank j's rows are one contiguous slice.
    send = t.contiguous().view(-1)
    in_splits = [(bounds[j + 1] - bounds[j]) * hpr * dim for j in range(world)]
    out_splits = [shard * hpr * dim] * world
    recv = torch.empty(sum(out_splits), dtype=t.dtype, device=t.device)
    dist.all_to_all_single(recv, send, output_split_sizes=out_splits, input_split_sizes=in_splits)
    chunk = shard * hpr * dim
    groups = [recv[j * chunk:(j + 1) * chunk].view(shard, hpr, dim) for j in range(world)]
    return torch.cat(groups, dim=1).unsqueeze(0)


def _gather_seq(hidden: torch.Tensor, bounds: list[int]) -> torch.Tensor:
    """[shard, C] -> [S, C]. Shards are uneven (by at most one row), and
    ``all_gather`` needs uniform shapes — pad to the max shard, then trim."""
    world = _S.world
    sizes = [bounds[j + 1] - bounds[j] for j in range(world)]
    pad_to = max(sizes)
    local = hidden
    if local.shape[0] < pad_to:
        local = torch.cat((local, torch.zeros(pad_to - local.shape[0], hidden.shape[1],
                                              dtype=hidden.dtype, device=hidden.device)))
    recv = [torch.empty(pad_to, hidden.shape[1], dtype=hidden.dtype, device=hidden.device)
            for _ in range(world)]
    dist.all_gather(recv, local.contiguous())
    return torch.cat([recv[j][:sizes[j]] for j in range(world)], dim=0)


def _assert_ranks_agree(hidden: torch.Tensor) -> None:
    """One scalar collective proving every rank assembled the same sequence.

    Ranks compute encodes redundantly; if a nondeterministic kernel ever broke
    lockstep, the collectives would silently produce garbage. Checked on the first
    forward after ``checked_forward`` is cleared: once per process under torchrun,
    once per generation under the plugin (sync.py clears it), not per step."""
    if _S.checked_forward:
        return
    _S.checked_forward = True
    local = hidden.float().sum()
    checks = [torch.empty_like(local) for _ in range(_S.world)]
    dist.all_gather(checks, local)
    reference = checks[0].item()
    for r, value in enumerate(checks[1:], start=1):
        drift = abs(value.item() - reference) / (abs(reference) + 1e-6)
        if drift > 1e-3:
            raise RuntimeError(
                f"USP ranks diverged before the first block: rank 0 checksum {reference}, "
                f"rank {r} {value.item()} (relative drift {drift:.2e}). Encodes are not "
                f"deterministic across ranks on this host; USP needs identical inputs.")


# ---------------------------------------------------------------------------
# Patches
# ---------------------------------------------------------------------------


def _usp_heads_attention(qkv_list):
    """Ulysses attention of this rank's shard: q/k/v ``[1, shard, H, D]`` (handed
    off in ``qkv_list``) -> ``[1, shard, H, D]``. Between the two all-to-alls the
    rank holds the FULL sequence for ``H / world`` heads, so ``pay_attention``
    computes exact full-sequence attention for those heads."""
    from shared.attention import pay_attention

    bounds = _S.bounds
    query, key, value = qkv_list
    qkv_list.clear()
    query = _seq_to_heads(query, bounds)
    key = _seq_to_heads(key, bounds)
    value = _seq_to_heads(value, bounds)
    output = pay_attention([query, key, value], recycle_q=True)
    del query, key, value
    return _heads_to_seq(output, bounds)


def _usp_pay_attention(qkv_list, *args, **kwargs):
    """Wrapper for transformer.py's ``pay_attention`` (its own name for
    ``shared.attention.pay_attention``): the DiT blocks' route to attention when
    their q/k/v come from the fused ``qkv_proj``. Its Sol arguments (``sol_tau``,
    ``sol3_prefix_tokens``, upstream v20.21) need nothing here: Sol is refused
    under USP before the blocks run (``_refuse_global_attention``)."""
    if not is_active() or _S.bounds is None:
        return _ORIG_PAY_ATTENTION(qkv_list, *args, **kwargs)
    return _usp_heads_attention(qkv_list)


def _usp_qkv_attention(x_list, q_proj, k_proj, v_proj, heads, head_dim, norm_rope, extra_proj=None, **kwargs):
    """Wrapper for ``shared.attention_kit.qkv_attention``: the DiT blocks' route
    to attention when MMGP split ``qkv_proj`` into q/k/v (``qkv_splitting``, the
    MiniMax H3 default). That path projects, normalizes and rotates the shard's
    rows itself and never reaches pay_attention, so without
    this hook each rank would attend over its own shard only -- plausible-looking
    garbage, not an error. Outside a USP block loop (the TokenRefiner, any other
    model) it is a passthrough."""
    if not is_active() or _S.bounds is None:
        return _ORIG_QKV_ATTENTION(x_list, q_proj, k_proj, v_proj, heads, head_dim, norm_rope,
                                   extra_proj=extra_proj, **kwargs)
    attention_fn = kwargs.get("attention_fn")
    if attention_fn is None and extra_proj is None:
        kwargs["attention_fn"] = lambda qkv_list, group: _usp_heads_attention(qkv_list)
    elif _VSA_CLASS is None or not isinstance(attention_fn, _VSA_CLASS):
        raise RuntimeError("Veda sparse attention is global-sequence-based and unsupported "
                           "under USP; run --attention sdpa or sage2 on a standard H3 variant.")
    # (VSA keeps its attention_fn: VSAAttention.__call__ is _usp_vsa_call, which
    # exchanges q/k/v and the gate -- the extra projection -- itself.)
    # The all-to-all splits the heads across ranks itself and needs all of them at
    # once: an Attention Head Split group (e.g. 7 of 56 heads, VSA's own level)
    # would not divide by the world size. head_split_level=0 keeps one group of
    # all heads.
    kwargs["head_split_level"] = 0
    return _ORIG_QKV_ATTENTION(x_list, q_proj, k_proj, v_proj, heads, head_dim, norm_rope,
                               extra_proj=extra_proj, **kwargs)


def _usp_vsa_call(self, qkv_list, group, gate_list):
    """Class-level wrapper for VSAAttention.__call__ (FastH3's video sparse
    attention). Both attention routes reach it: as ``qkv_attention``'s
    ``attention_fn`` (split q/k/v, the gate as its extra projection) and
    directly from ``Attention.forward`` (fused ``qkv_proj``). q/k/v and the gate
    ``[1, shard, H, D]`` take the Ulysses exchange, so VSA runs unchanged on the
    FULL sequence -- the global row order its tile layout was planned for --
    for this rank's ``H / world`` heads; it is head-separable (module docstring),
    so the result is single-GPU VSA's for those heads."""
    if not is_active() or _S.bounds is None:
        return _ORIG_VSA_CALL(self, qkv_list, group, gate_list)
    from shared.attention_kit import HeadGroup

    bounds = _S.bounds
    query, key, value = qkv_list
    qkv_list.clear()
    gate = gate_list[0]
    gate_list.clear()
    heads = query.shape[2]
    if len(group.q) != heads:
        raise RuntimeError("USP VSA needs every head in one call (head_split_level=0); "
                           f"got a group of {len(group.q)} of {heads} heads.")
    hpr = heads // _S.world
    local = range(group.q.start + _S.rank * hpr, group.q.start + (_S.rank + 1) * hpr)
    # One tensor at a time: each shard copy is released as soon as it is exchanged.
    qkv_list = [_seq_to_heads(query, bounds)]
    query = None
    qkv_list.append(_seq_to_heads(key, bounds))
    key = None
    qkv_list.append(_seq_to_heads(value, bounds))
    value = None
    gate_list = [_seq_to_heads(gate, bounds)]
    gate = None
    output = _ORIG_VSA_CALL(self, qkv_list, HeadGroup(local, local, None), gate_list)
    return _heads_to_seq(output, bounds)


def _usp_graph_gate():
    """mmgp CUDA-graph gate (``cuda_graphs.register_gate``): the blocks run
    collectives, so they stay eager while USP is active."""
    return "USP sequence parallelism runs collectives inside the DiT blocks" if is_active() else None


def _refuse_global_attention(model):
    """Sol and Veda plan their work over the global sequence / video grid inside
    the attention call. VSA plans in begin_forward (global layout, before the
    shard) and attends the full sequence after the exchange: supported."""
    from mmgp import offload

    # upstream v20.21: Sol (and Sol3) is an attention mode, no longer a switch on the model's sol_attention
    if offload.shared_state.get("_attention") in ("sol", "sol3"):
        raise RuntimeError("Sol sparse attention is global-sequence-based and unsupported "
                           "under USP; run --attention sdpa or sage2.")
    policy = getattr(model, "veda_attention", None)
    if policy is not None and policy.enabled:
        raise RuntimeError("VEDA sparse attention is global-sequence-based "
                           "and unsupported under USP; run a standard H3 variant.")
    policy = getattr(model, "vsa_attention", None)
    if policy is not None and policy.enabled and _ORIG_VSA_CALL is None:
        raise RuntimeError("VSA is enabled but usp.activate() could not hook VSAAttention "
                           "(models.minimax_h3.vsa failed to import); refusing shard-local VSA.")


def _usp_forward(self, video_x, audio_x, sigma_video, sigma_audio, context, payload,
                 spectrum=None, first_block_cache=None):
    """Rank-aware copy of MiniMaxH3Model.forward (transformer.py:846-1099).

    Kept as close to upstream as possible; the USP deltas are marked. Pinned to
    the upstream revision this branch tracks (v20.21, 4f8d5edd) — re-diff on upstream
    bumps; runpod_worker/tests/test_usp_drift.py fails when the original moves.
    Upstream paths this copy drops are refused up front instead of ported: the
    Spectrum forecast branch and the FirstBlockCache loop (step caches), the
    ControlNet-Union control stream, VDN's per-block planning, and several images
    denoised as one batch (H3 image models; one sharded sequence per forward here)."""
    from mmgp import cuda_graphs
    from shared.kernels import ops as kernels

    from models.minimax_h3 import transformer as T

    if not is_active():
        return _ORIG_FORWARD(self, video_x, audio_x, sigma_video, sigma_audio, context,
                             payload, spectrum=spectrum, first_block_cache=first_block_cache)
    # ---- USP delta: refuse what this copy does not shard ----------------
    if spectrum is not None or first_block_cache is not None:
        raise RuntimeError("skip_steps_cache (spectrum/first_block) is unsupported under USP; "
                           "disable the step cache.")
    if payload.get("control_rows") is not None:
        raise RuntimeError("ControlNet-Union control streams are unsupported under USP: the control "
                           "stream and its skip row ranges are full-sequence.")
    if hasattr(self.blocks[0].attn, "vdn"):
        raise RuntimeError("VDN hybrid attention is global-sequence-based and unsupported under USP.")
    if video_x.shape[0] > 1:
        raise RuntimeError("Several images denoised at once (batch > 1) are unsupported under USP: "
                           "set the number of images to 1.")
    # ---- end USP delta ----------------------------------------------------

    device, dtype = video_x.device, self.dtype or next(self.blocks.parameters()).dtype
    video_dtype, audio_dtype = video_x.dtype, audio_x.dtype
    _, _, latent_t, latent_h, latent_w = video_x.shape
    sigma_video = sigma_video.flatten()
    if sigma_video.numel() not in (1, latent_t):
        raise ValueError(f"MiniMax H3 received {sigma_video.numel()} video sigmas for {latent_t} latent frames")
    # A nearly clean anchor (known frames of a ControlNet or a Remake window) must not set the text/audio prefix's noise level.
    base_video_sigma = sigma_video.max()
    audio_t = audio_x.shape[-1]
    text_tags = payload["text_token_tags"].view(-1).cpu()
    layout = self._layout(text_tags, latent_t, latent_h, latent_w, audio_t, payload)
    target_video_order = payload.get("target_video_order")
    target_video_inverse_order = payload.get("target_video_inverse_order")
    target_video_fixed_rows = payload.get("target_video_fixed_rows", 0)
    target_video_mask_active = payload.get("target_video_mask_active", False)

    # (USP delta: no Spectrum forecast branch here -- spectrum is refused above.)
    hidden = self._prepare_graph_input(video_x, audio_x, context, payload, layout, dtype)
    if hidden is None:
        video_x = video_x.to(torch.float32)
        video_rows = T.patchify_video(video_x, self.patch_size)
        video_x= None
        if target_video_order is not None:
            video_rows = video_rows.index_select(0, target_video_order)
        audio_x = audio_x.to(torch.float32)
        audio_rows = T.pack_audio(audio_x)
        audio_x = None
        cond_video, cond_audio = payload.get("cond_video_rows"), payload.get("cond_audio_rows")
        if cond_video is not None:
            video_rows = torch.cat((cond_video.to(device), video_rows))
        if cond_audio is not None:
            audio_rows = torch.cat((cond_audio.to(device), audio_rows))
        text_embeds = context[0]
        if text_embeds.shape[-1] != self.hidden_size:
            text_embeds = self.preprocess_text_embeds(context)[0]
        hidden = torch.empty(layout.sequence_length, self.hidden_size, dtype=dtype, device=device)
        hidden.index_copy_(0, layout.text_indices.to(device), text_embeds)
        del text_embeds
        T._project_into(hidden, layout.video_indices.to(device), self.video_patch_proj, video_rows, dtype)
        del video_rows
        if self.audio_patch_proj is not None:
            T._project_into(hidden, layout.audio_indices.to(device), self.audio_patch_proj, audio_rows, dtype)
        del audio_rows
    else:
        video_x = audio_x = None

    video_time = float(1.0 - base_video_sigma)
    condition_video_time = max(video_time, T.VISUAL_COND_TIMESTEP)
    keyframe_times = T._keyframe_timesteps(payload.get("keyframes"), latent_h // self.patch_size[1] * (latent_w // self.patch_size[2]))
    timestep, timestep_indices = T.build_row_timesteps(
        layout,
        video_time,
        float(1.0 - sigma_audio.flatten()[0]),
        condition_video_time,
        T.AUDIO_COND_TIMESTEP,
        keyframe_timesteps=keyframe_times,
    )
    timestep, timestep_indices = timestep.to(device), timestep_indices.to(device)
    target_video_rows = latent_t * (latent_h // self.patch_size[1]) * (latent_w // self.patch_size[2])
    video_start = layout.sequence_length - target_video_rows
    video_head_row = int(timestep_indices[video_start])
    frame_rows = grouped_segments = None
    if target_video_order is not None:
        timestep, timestep_indices, video_head_row, grouped_segments = T._grouped_video_timestep_rows(
            timestep, timestep_indices, video_start, target_video_rows,
            target_video_fixed_rows, target_video_mask_active)
    elif sigma_video.numel() == latent_t:
        timestep, timestep_indices, video_head_row, frame_rows = T._frame_video_timestep_rows(timestep, timestep_indices, sigma_video, target_video_rows)
    endpoints = None
    lora_offsets = payload.get("hyperflow_lora")  # (LoraAdaLNOffsets, multiplier): HyperFlow's 8-step LoRA on a pruned model
    if self.endpoint_gate is not None or lora_offsets is not None:  # HyperFlow: one (t, r) pair per row; rows pinned at their own noise level (fixed, anchored) keep r = t
        rows_per_frame = target_video_rows // latent_t
        spans = (grouped_segments if grouped_segments is not None else
                 [(video_start + index * rows_per_frame, video_start + (index + 1) * rows_per_frame, int(row) * 3) for index, row in enumerate(frame_rows)]
                 if frame_rows is not None else [])
        pinned = [(start, stop, value) for start, stop, row in spans if (value := float(timestep[row // 3])) != video_time]
        video_endpoint, audio_endpoint = payload["endpoint_sigmas"]
        timestep, endpoints, timestep_indices = T.two_time_rows(layout, timestep, timestep_indices, (1.0 - float(video_endpoint), 1.0 - float(audio_endpoint)),
                                                                condition_video_time, keyframe_times, pinned)
        frame_rows = grouped_segments = None
        runs = T.row_runs(timestep_indices, video_start, layout.sequence_length)
        video_head_row = runs[0][2] if len(runs) == 1 else runs
    adaln_indices = timestep_indices * 3 + layout.token_tags.to(device).clamp_min(0)
    changes = torch.cat((torch.ones(1, dtype=torch.bool, device=device), adaln_indices[1:] != adaln_indices[:-1],
                         torch.ones(1, dtype=torch.bool, device=device))).nonzero().flatten()
    segments = [(int(changes[index]), int(changes[index + 1]), int(adaln_indices[changes[index]]))
                for index in range(changes.numel() - 1)]
    if frame_rows is not None:
        segments = [segment for segment in segments if segment[0] < video_start]
        rows_per_frame = target_video_rows // latent_t
        segments.extend((video_start + index * rows_per_frame, video_start + (index + 1) * rows_per_frame,
                         int(row) * 3 + T.MINIMAX_H3_VIDEO_TAG) for index, row in enumerate(frame_rows))
    elif grouped_segments is not None:
        segments = [segment for segment in segments if segment[0] < video_start]
        segments.extend(grouped_segments)
    block_offsets = final_temb = None
    if lora_offsets is not None:  # the pruned curve at t, each block's AdaLN offsets of the rows' (t, r) pairs in extra columns
        temb = self._time_embedding(timestep)
        block_offsets, final_offsets = lora_offsets[0].gather(lora_offsets[0].rows(timestep, endpoints), lora_offsets[1], device)
        final_temb = torch.cat((temb, final_offsets.to(temb.dtype)), dim=1)
        del final_offsets
    else:
        temb = self._time_embedding(timestep, endpoints=endpoints)
    ref2va_temb = self._time_embedding(timestep, self.ref2va_adaln_t_table) if self.hybrid_ref2va_blocks is not None else None
    rope = payload.get("rope")
    if rope is None:
        positions = layout.position_ids.to(torch.float32)
        frequencies = positions.unsqueeze(-1) * self.rope.inv_freq.detach().cpu().view(1, 1, -1)
        rope = T._rope_table(torch.cat(frequencies.unbind(dim=1), dim=-1), dtype).to(device)
        if target_video_order is not None:
            target_rope = rope[:, video_start:].index_select(1, target_video_order)
            rope[:, video_start:].copy_(target_rope)
            del target_rope
        payload["rope"] = rope
        del positions, frequencies
    del adaln_indices, changes
    target_audio_rows = audio_t * 2
    audio_start = video_start - target_audio_rows
    mode = T.offload.shared_state.get("_attention")
    if mode == "sol" and target_video_order is not None:
        raise ValueError("MiniMax H3 grouped masked denoising is not compatible with Sol Attention")
    self.sol_attention.update(layout.video_indices[layout.num_condition_video_rows], payload["attention_sparsity"], mode)
    if hasattr(self, "veda_attention"):
        self.veda_attention.begin_forward(layout, (latent_t, latent_h // self.patch_size[1], latent_w // self.patch_size[2]), payload, device, dtype)
    if hasattr(self, "vsa_attention"):
        self.vsa_attention.begin_forward(layout, (latent_t, latent_h // self.patch_size[1], latent_w // self.patch_size[2]), payload, device, dtype)
    _refuse_global_attention(self)  # USP delta
    # VDN is refused above, so upstream's `if not hasattr(self.blocks[0].attn, "vdn")` always holds.
    rope = kernels.prepare_split_half_rope(rope)
    # (USP delta: no control stream setup -- control_rows is refused above.)

    # ---- USP delta: shard the sequence across ranks --------------------
    if _S.sync is not None:
        # Plugin lockstep gate: rank 0 checks its abort flag, then every rank confirms it
        # is entering this same forward before the first collective. A rank that stopped
        # (abort, error) answers instead of joining, so no rank waits inside NCCL alone.
        _S.sync.before_forward(self)
    _assert_ranks_agree(hidden)
    bounds = _shard_bounds(layout.sequence_length, _S.world)
    lo, hi = bounds[_S.rank], bounds[_S.rank + 1]
    hidden = hidden[lo:hi].contiguous()
    shard_segments = _shard_segments(segments, lo, hi)
    # rope is [1, seq, 1, pairs, 2], or (that, its Kitchen-packed twin [1, seq, 1, pairs, 2, 2]).
    shard_rope = tuple(table[:, lo:hi] for table in rope) if isinstance(rope, tuple) else rope[:, lo:hi]
    _S.bounds = bounds
    # (USP delta: no extreme low-VRAM mode, upstream's attention_kit.plan_extreme around the blocks: its inputs given by ranges of
    # rows would bypass the sequence exchange, and each rank holds 1 / world of the sequence already.)
    try:
        with cuda_graphs.scope():  # _usp_graph_gate keeps every block eager
            # USP delta: no per-block self._check_interrupt(). One rank raising between
            # blocks would leave the others in the next all-to-all; aborts are honored at
            # the next forward instead (sync.before_forward), about one step later.
            for block_index in self.kept_blocks:  # HyperFlow-pruned models drop blocks
                block = self.blocks[block_index]
                block_temb = ref2va_temb if ref2va_temb is not None and self.hybrid_ref2va_blocks[0] <= block_index <= self.hybrid_ref2va_blocks[1] else temb
                if block_offsets is not None:
                    block_temb = torch.cat((temb, block_offsets[block_index].to(temb.dtype)), dim=1)
                h_list = [hidden]
                hidden = None
                hidden = block(h_list, block_temb, shard_segments, shard_rope)
    finally:
        _S.bounds = None
    del shard_rope
    hidden = _gather_seq(hidden, bounds)
    # ---- end USP delta: from here identical on every rank --------------

    audio_row = int(timestep_indices[audio_start + min(layout.num_target_condition_audio_latents,
                                                       max(audio_t - 1, 0))])
    dwd_convert = payload.pop("dwd_convert", None)  # the last step of a DWD model: its head reads the video rows the final layer is about to consume
    dwd_features = None if dwd_convert is None else self.dwd_head.features(hidden[video_start:layout.sequence_length], timestep, video_head_row, dtype)
    h_list = [hidden]
    hidden = None
    final_input, length = temb if final_temb is None else final_temb, layout.sequence_length
    # (USP delta: batch == 1 only -- batch > 1 is refused above.)
    video, audio = self.final_layer(h_list, final_input, (video_start, length, video_head_row), (audio_start, video_start, audio_row))
    del temb, ref2va_temb, rope, timestep_indices, block_offsets, final_temb, final_input
    if target_video_inverse_order is not None:
        video = video.index_select(0, target_video_inverse_order)
    video = T._to_dtype([video], video_dtype)
    audio = T.unpack_audio(T._to_dtype([audio], audio_dtype))
    # The DWD head decodes after the gather, outside the sharded blocks (_S.bounds is None: attention is not exchanged), the same
    # frames on every rank.
    if dwd_features is not None:
        if target_video_inverse_order is not None:
            dwd_features = dwd_features.index_select(0, target_video_inverse_order)
        features_list, dwd_features = [dwd_features], None
        payload["dwd_video"] = self.dwd_head.decode(features_list, (latent_t, latent_h // self.patch_size[1], latent_w // self.patch_size[2]), dwd_convert, self._interrupt)
    return T.unpatchify_video_tokens(video, latent_t, latent_h, latent_w, self.latents_dim, self.patch_size), audio


_ORIG_FORWARD = None
_ORIG_PAY_ATTENTION = None
_ORIG_QKV_ATTENTION = None
_ORIG_VSA_CALL = None
_VSA_CLASS = None


def activate(timeout_s: float | None = None) -> int:
    """Initialize NCCL from torchrun-style env and patch the model classes.

    Call BEFORE the model loads (class-level patch — instances inherit it).
    Returns this process's rank. Safe to call when WORLD_SIZE is unset or 1:
    patches become passthroughs. ``timeout_s`` bounds each NCCL collective
    (torch's default when None)."""
    global _ORIG_FORWARD, _ORIG_PAY_ATTENTION, _ORIG_QKV_ATTENTION, _ORIG_VSA_CALL, _VSA_CLASS

    world = int(os.environ.get("WORLD_SIZE", "1"))
    _S.world = world
    _S.rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        if not dist.is_initialized():
            local = int(os.environ.get("LOCAL_RANK", _S.rank))
            torch.cuda.set_device(local % max(torch.cuda.device_count(), 1))
            if timeout_s is None:
                dist.init_process_group("nccl")
            else:
                import datetime

                dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=timeout_s))
        heads = 56  # MiniMaxH3 num_attention_heads; checked again at first a2a by shape math
        if heads % world:
            raise RuntimeError(f"world size {world} must divide {heads} attention heads")
    _S.enabled = world > 1

    from mmgp import cuda_graphs
    from shared import attention_kit

    from models.minimax_h3 import transformer as T
    if _ORIG_FORWARD is None:
        _ORIG_FORWARD = T.MiniMaxH3Model.forward
        T.MiniMaxH3Model.forward = _usp_forward
    if _ORIG_PAY_ATTENTION is None:
        # the fused-qkv_proj blocks call pay_attention by transformer.py's name for it, so rebinding that name reaches them
        _ORIG_PAY_ATTENTION = T.pay_attention
        T.pay_attention = _usp_pay_attention
    if _ORIG_QKV_ATTENTION is None:
        # transformer.py calls attention_kit.qkv_attention through the module, so
        # rebinding the module attribute reaches every block.
        _ORIG_QKV_ATTENTION = attention_kit.qkv_attention
        attention_kit.qkv_attention = _usp_qkv_attention
    if _ORIG_VSA_CALL is None:
        try:  # Triton-only; without it no VSA model can load, and _refuse_global_attention guards the rest
            from models.minimax_h3.vsa.attention import VSAAttention
        except ImportError:
            VSAAttention = None
        if VSAAttention is not None:
            _VSA_CLASS = VSAAttention
            _ORIG_VSA_CALL = VSAAttention.__call__
            VSAAttention.__call__ = _usp_vsa_call
    cuda_graphs.register_gate(_usp_graph_gate)
    return _S.rank


def deactivate() -> None:
    """Undo :func:`activate`: restore the original classes and leave the process group.

    Models loaded while USP was active keep the restored methods (the patches are
    class-level), but release them anyway so nothing cached for the sharded forward
    survives."""
    global _ORIG_FORWARD, _ORIG_PAY_ATTENTION, _ORIG_QKV_ATTENTION, _ORIG_VSA_CALL, _VSA_CLASS

    from shared import attention_kit

    from models.minimax_h3 import transformer as T
    if _ORIG_FORWARD is not None:
        T.MiniMaxH3Model.forward = _ORIG_FORWARD
        _ORIG_FORWARD = None
    if _ORIG_PAY_ATTENTION is not None:
        T.pay_attention = _ORIG_PAY_ATTENTION
        _ORIG_PAY_ATTENTION = None
    if _ORIG_QKV_ATTENTION is not None:
        attention_kit.qkv_attention = _ORIG_QKV_ATTENTION
        _ORIG_QKV_ATTENTION = None
    if _ORIG_VSA_CALL is not None:
        _VSA_CLASS.__call__ = _ORIG_VSA_CALL
        _ORIG_VSA_CALL = _VSA_CLASS = None
    _S.enabled = False  # _usp_graph_gate stays registered and now always allows graphs
    _S.sync = None
    _S.world, _S.rank = 1, 0
    _S.checked_forward = False
    if dist.is_initialized():
        dist.destroy_process_group()
