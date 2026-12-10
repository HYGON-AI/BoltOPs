"""GDN recurrence with ABarrier async loads and CTA-wide LDS synchronization.

Historical WASP entry point names are retained for callers. All four waves run
the chunk loop. Native copies use test-wait loops; LDS reuse uses s_barrier.
"""
import inspect
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna4 import async_copy
from triton.experimental.gluon.language.amd.hcu import MlsSharedLayout, matrix_load
from boltops.utility import arch_info
from .chunk_delta_h import chunk_gated_delta_rule_fwd_h
from boltops.fla.common.triton.utils import prepare_chunk_indices, prepare_chunk_offsets

_SIGNATURE = inspect.signature(chunk_gated_delta_rule_fwd_h)


@gluon.jit
def _ready(BARRIER: gl.constexpr):
    # Copies are tracked by ABarrier. Normal LDS reads have already drained at
    # the CTA rendezvous before _prefetch, so arrival needs no lgkmcnt wait.
    gl.inline_asm_elementwise(
        "s_abarrier_arrive $0, " + BARRIER + ", 1",
        constraints="=s,~{memory}", args=[], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _wait(BARRIER: gl.constexpr, phase):
    # Poll s_abarrier_test_wait: its status is zero while the
    # phase is pending and nonzero once it is complete, so spin until nonzero.
    # The loop stays inside one asm block, so no compiler control flow is
    # introduced between the wait and the LDS reads this wait guards.
    if phase == 0:
        gl.inline_asm_elementwise(
            "2:\n\ts_abarrier_test_wait $0, " + BARRIER + ", 0\n\t"
            "s_cmp_eq_u32 $0, 0\n\ts_cbranch_scc1 2b",
            constraints="=s,~{memory},~{scc}", args=[], dtype=gl.int32,
            is_pure=False, pack=1)
    else:
        gl.inline_asm_elementwise(
            "2:\n\ts_abarrier_test_wait $0, " + BARRIER + ", 1\n\t"
            "s_cmp_eq_u32 $0, 0\n\ts_cbranch_scc1 2b",
            constraints="=s,~{memory},~{scc}", args=[], dtype=gl.int32,
            is_pure=False, pack=1)


@gluon.jit
def _sequence(BARRIER: gl.constexpr):
    gl.inline_asm_elementwise(
        "s_abarrier_seq " + BARRIER + "\n\ts_mov_b32 $0, 0",
        constraints="=s,~{memory}", args=[], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _barrier_lifetime(INIT: gl.constexpr):
    # IDs 1/3/5 track weights/values/keys. Each is reused after every wave
    # finishes the previous test-wait and reaches the operand-read rendezvous.
    # Elect one wave. Only its scalar instruction initializes/retires each ID.
    threads = gl.arange(0, 256, layout=gl.BlockedLayout([1], [64], [4], [0]))
    if INIT:
        gl.inline_asm_elementwise(
            "v_readfirstlane_b32 $0, $1\n\ts_cmp_eq_u32 $0, 0\n\t"
            "s_cbranch_scc0 1f\n\ts_abarrier_init 1, 4\n\t"
            "s_abarrier_init 3, 4\n\t"
            "s_abarrier_init 5, 4\n1:",
            constraints="=&s,v,~{memory},~{scc}", args=[threads], dtype=gl.int32,
            is_pure=False, pack=1)
    else:
        gl.inline_asm_elementwise(
            "v_readfirstlane_b32 $0, $1\n\ts_cmp_eq_u32 $0, 0\n\t"
            "s_cbranch_scc0 1f\n\ts_abarrier_inv 1\n\t"
            "s_abarrier_inv 3\n\t"
            "s_abarrier_inv 5\n1:",
            constraints="=&s,v,~{memory},~{scc}", args=[threads], dtype=gl.int32,
            is_pure=False, pack=1)


@gluon.jit
def _lds_barrier():
    # Keep this visible to compiler shared-memory dependency analysis, so it
    # does not insert a second barrier before the protected operand loads.
    gl.thread_barrier()


@gluon.jit
def _prefetch(keys, weights, values, shared, key_shared, u_shared,
              begin, length, head, chunk, H: gl.constexpr, HG: gl.constexpr,
              BV: gl.constexpr, FULL_CHUNKS: gl.constexpr, USE_MLS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    rows = gl.arange(0, 64, layout=gl.SliceLayout(1, layout))
    dims = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    u_copy_layout: gl.constexpr = gl.BlockedLayout([1, 8], [512 // BV, BV // 8], [4, 1], [1, 0])
    times = chunk * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, u_copy_layout))
    columns = gl.program_id(0) * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, u_copy_layout))
    value_offsets = ((begin + times[:, None]) * H + head) * 128 + columns[None, :]
    u_mls: gl.constexpr = USE_MLS and BV == 64
    load_times = chunk * 64 + rows
    _sequence("1")
    if USE_MLS:
        matrix_load(shared, weights + ((begin + chunk * 64) * H + head) * 128,
                    (64 if FULL_CHUNKS else gl.minimum(64, length - chunk * 64), 128), (H * 128, 1), (0, 0),
                    warps=(4, 1), boundary_check=() if FULL_CHUNKS else (0,))
    else:
        async_copy.buffer_load_to_shared(shared, weights,
            (((begin + load_times[:, None]) * H + head) * 128 + dims[None, :]).to(gl.int32),
            load_times[:, None] < length, other=0)
    _ready("1")
    _sequence("3")
    if u_mls:
        matrix_load(u_shared, values + ((begin + chunk * 64) * H + head) * 128,
                    (64 if FULL_CHUNKS else gl.minimum(64, length - chunk * 64), 128), (H * 128, 1),
                    (0, gl.program_id(0) * BV), warps=(4, 1), boundary_check=() if FULL_CHUNKS else (0,))
    else:
        async_copy.buffer_load_to_shared(u_shared, values,
            gl.convert_layout(value_offsets.to(gl.int32), u_copy_layout),
            gl.convert_layout(times < length, gl.SliceLayout(1, u_copy_layout))[:, None], other=0)
    _ready("3")
    _sequence("5")
    if USE_MLS:
        matrix_load(key_shared, keys + ((begin + chunk * 64) * HG + head // (H // HG)) * 128,
                    (64 if FULL_CHUNKS else gl.minimum(64, length - chunk * 64), 128), (HG * 128, 1), (0, 0),
                    warps=(4, 1), boundary_check=() if FULL_CHUNKS else (0,))
    else:
        async_copy.buffer_load_to_shared(key_shared, keys,
            (((begin + load_times[:, None]) * HG + head // (H // HG)) * 128 + dims[None, :]).to(gl.int32),
            load_times[:, None] < length, other=0)
    _ready("5")


@gluon.jit
def _gate_factors(gates, begin, length, head, times, chunk,
                  H: gl.constexpr, FULL_CHUNKS: gl.constexpr, USE_EXP2: gl.constexpr):
    if FULL_CHUNKS:
        gate = gl.load(gates + (begin + times) * H + head)
    else:
        gate = gl.load(gates + (begin + times) * H + head, times < length, other=0)
    last_time = gl.minimum((chunk + 1) * 64, length) - 1
    last_gate = gl.load(gates + (begin + last_time) * H + head)
    difference = last_gate - gate
    if FULL_CHUNKS:
        difference = gl.where(difference <= 0, difference, float("-inf"))
    else:
        difference = gl.where((times < length) & (difference <= 0), difference, float("-inf"))
    if USE_EXP2:
        gate_factor = gl.exp2(difference)
        state_factor = gl.exp2(last_gate)
    else:
        gate_factor = gl.exp2(difference * 1.4426950408889634)
        state_factor = gl.exp2(last_gate * 1.4426950408889634)
    return gate_factor, state_factor


@gluon.jit
def _consume(keys, weights, chunk_offsets, HG: gl.constexpr, values, gates, initial, states, residuals, final, indices, shared, key_shared, h_shared, u_shared, v_shared, T, cu_seqlens,
             H: gl.constexpr, BV: gl.constexpr, USE_INITIAL: gl.constexpr,
             HAS_INDICES: gl.constexpr, STATE_ROWS: gl.constexpr,
             IS_VARLEN: gl.constexpr,
             USE_EXP2: gl.constexpr, SAVE_VALUE: gl.constexpr, SAVE_FINAL: gl.constexpr,
             STATE_VK: gl.constexpr, SMALL: gl.constexpr, PREDICTION_KWIDTH: gl.constexpr,
             WEIGHTED_K_MAJOR: gl.constexpr, FULL_CHUNKS: gl.constexpr,
             USE_MLS: gl.constexpr):
    state_waves: gl.constexpr = [1,4] if STATE_VK else [4,1]
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=3, instr_shape=[16, 16, 16], mmac_layout=gl.amd.MmacLayout.LIT,
        warps_per_cta=state_waves, tiles_per_warp=[1,2])
    prediction_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=3, instr_shape=[16,16,16], mmac_layout=gl.amd.MmacLayout.LIT, warps_per_cta=[4,1])
    prediction_a: gl.constexpr = gl.DotOperandLayout(0,prediction_mma,PREDICTION_KWIDTH)
    prediction_b: gl.constexpr = gl.DotOperandLayout(1,prediction_mma,PREDICTION_KWIDTH)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 4)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 4)
    sequence = gl.program_id(1) // H
    head = gl.program_id(1) % H
    if IS_VARLEN:
        begin = gl.load(cu_seqlens + sequence).to(gl.int32)
        length = (gl.load(cu_seqlens + sequence + 1) - begin).to(gl.int32)
    else:
        begin = sequence * T
        length = T
    first_chunk = gl.load(chunk_offsets + sequence).to(gl.int32) if IS_VARLEN else sequence * gl.cdiv(T, 64)
    if STATE_VK:
        state_keys = gl.arange(0, 128, layout=gl.SliceLayout(0, mma))
        state_values = gl.program_id(0) * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, mma))
        state_elements = state_values[:, None] * 128 + state_keys[None, :]
        state = gl.zeros((BV, 128), gl.float32, layout=mma)
    else:
        state_keys = gl.arange(0, 128, layout=gl.SliceLayout(1, mma))
        state_values = gl.program_id(0) * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, mma))
        state_elements = state_values[None, :] * 128 + state_keys[:, None]
        state = gl.zeros((128, BV), gl.float32, layout=mma)
    state_offsets = (sequence * H + head) * 16384 + state_elements
    if USE_INITIAL:
        state_index = gl.load(indices + sequence) if HAS_INDICES else sequence
        state = gl.load(initial + (state_index.to(gl.int64) * H + head) * 16384 + state_elements,
                        (state_index >= 0) & (state_index < STATE_ROWS), other=0)
    time_rows = gl.arange(0, 64, layout=gl.SliceLayout(1, prediction_mma))
    value_columns = gl.program_id(0) * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, prediction_mma))
    if WEIGHTED_K_MAJOR:
        weighted_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        weighted_shared = v_shared._reinterpret(gl.bfloat16, [BV, 64], weighted_layout)
    _barrier_lifetime(True)
    # Required initialization rendezvous: no wave may sequence/arrive/test
    # until the elected wave has initialized all three ABarriers.
    gl.thread_barrier()
    u_mls: gl.constexpr = USE_MLS and BV == 64
    num_chunks = gl.cdiv(length, 64)
    if num_chunks > 0:
        _prefetch(keys, weights, values, shared, key_shared, u_shared,
                  begin, length, head, 0, H, HG, BV, FULL_CHUNKS, USE_MLS)
    for chunk in range(num_chunks):
        times = chunk * 64 + time_rows
        value_offsets = ((begin + times[:, None]) * H + head) * 128 + value_columns[None, :]
        # Export the incoming state in the public V,K order, before updating it.
        state_base = ((first_chunk + chunk) * H + head) * 16384
        if STATE_VK:
            gl.store(states + state_base + state_elements, state.to(gl.bfloat16))
        else:
            export_elements = state_values[:, None] * 128 + state_keys[None, :]
            gl.store(states + state_base + export_elements, state.permute((1, 0)).to(gl.bfloat16))
        if STATE_VK:
            h_shared.store(state.to(gl.bfloat16))
        else:
            h_shared.store(state.permute((1, 0)).to(gl.bfloat16))
        _lds_barrier()
        _wait("1", chunk & 1)
        weight_tile = async_copy.load_shared_relaxed(shared, prediction_a)
        state_operand = h_shared.permute((1, 0)).load(prediction_b)
        # BV32 benefits from preparing gates before prediction. BV64 keeps
        # them late to avoid lengthening live ranges across the larger MMAC.
        if BV == 32:
            gate_factor, state_factor = _gate_factors(
                gates, begin, length, head, times, chunk, H, FULL_CHUNKS, USE_EXP2)
        prediction = gl.amd.cdna3.mfma(weight_tile, state_operand,
                    gl.zeros((64, BV), gl.float32, layout=prediction_mma))
        _wait("3", chunk & 1)
        if u_mls:
            value_tile = gl.convert_layout(async_copy.load_shared_relaxed(u_shared, prediction_a), prediction_mma)
        else:
            value_tile = async_copy.load_shared_relaxed(u_shared, prediction_mma)
        residual = value_tile.to(gl.float32) - prediction
        if SAVE_VALUE:
            if FULL_CHUNKS:
                gl.store(residuals + value_offsets, residual.to(gl.bfloat16))
            else:
                gl.store(residuals + value_offsets, residual.to(gl.bfloat16), times[:, None] < length)
        if BV != 32:
            gate_factor, state_factor = _gate_factors(
                gates, begin, length, head, times, chunk, H, FULL_CHUNKS, USE_EXP2)
        weighted = residual * gate_factor[:, None]
        state = state * state_factor
        if STATE_VK and WEIGHTED_K_MAJOR:
            weighted_shared.store(weighted.permute((1, 0)).to(gl.bfloat16))
        else:
            v_shared.store(weighted.to(gl.bfloat16))
        _lds_barrier()
        _wait("5", chunk & 1)
        if STATE_VK:
            if WEIGHTED_K_MAJOR:
                weighted_operand = weighted_shared.load(dot_a)
            else:
                weighted_operand = v_shared.permute((1, 0)).load(dot_a)
            key_operand = async_copy.load_shared_relaxed(key_shared, dot_b)
            # All waves have copied the current operands to registers before
            # the next transfer overwrites their shared-memory storage.
            _lds_barrier()
            if chunk + 1 < num_chunks:
                _prefetch(keys, weights, values, shared, key_shared, u_shared,
                          begin, length, head, chunk + 1, H, HG, BV, FULL_CHUNKS, USE_MLS)
            state = gl.amd.cdna3.mfma(weighted_operand, key_operand, state)
        else:
            weighted_operand = v_shared.load(dot_b)
            key_operand = async_copy.load_shared_relaxed(key_shared.permute((1, 0)), dot_a)
            _lds_barrier()
            if chunk + 1 < num_chunks:
                _prefetch(keys, weights, values, shared, key_shared, u_shared,
                          begin, length, head, chunk + 1, H, HG, BV, FULL_CHUNKS, USE_MLS)
            state = gl.amd.cdna3.mfma(key_operand, weighted_operand, state)
    # Every wave has completed its last test-wait before IDs are retired.
    gl.thread_barrier()
    _barrier_lifetime(False)
    if SAVE_FINAL:
        gl.store(final + state_offsets, state)


@gluon.jit
def chunk_wasp_async_kernel(keys, weights, values, gates, initial, states, residuals, final, indices, cu_seqlens, chunk_offsets,
                      T, H: gl.constexpr, HG: gl.constexpr, BV: gl.constexpr,
                      USE_INITIAL: gl.constexpr, USE_EXP2: gl.constexpr,
                      SAVE_VALUE: gl.constexpr, SAVE_FINAL: gl.constexpr,
                      HAS_INDICES: gl.constexpr, STATE_ROWS: gl.constexpr,
                      IS_VARLEN: gl.constexpr,
                      STATE_VK: gl.constexpr = False, SMALL: gl.constexpr = False,
                      PREDICTION_KWIDTH: gl.constexpr = 4,
                      WEIGHTED_K_MAJOR: gl.constexpr = False,
                      PARTITION_REGS: gl.constexpr = (64, 192),
                      FULL_CHUNKS: gl.constexpr = False,
                      USE_MLS: gl.constexpr = False):
    gl.static_assert(not FULL_CHUNKS or not IS_VARLEN, "Full chunks require fixed length")
    # Fixed four-wave CTA; PARTITION_REGS is accepted for compatibility.
    layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 16, [1, 0])
    shared = gl.allocate_shared_memory(gl.bfloat16, (64, 128),
        MlsSharedLayout(0, (64, 64), 16) if USE_MLS else layout)
    matrix_layout: gl.constexpr = gl.SwizzledSharedLayout(8,2,2,[1,0])
    key_shared = gl.allocate_shared_memory(gl.bfloat16, (64, 128),
        MlsSharedLayout(1, (64, 64), 16) if USE_MLS else matrix_layout)
    h_shared = gl.allocate_shared_memory(gl.bfloat16, (BV, 128), layout)
    u_layout: gl.constexpr = gl.SwizzledSharedLayout(8,1,BV // 8,[1,0])
    u_shared = gl.allocate_shared_memory(gl.bfloat16,(64,BV),
        MlsSharedLayout(0, (64, 64), 16) if (USE_MLS and BV == 64) else u_layout)
    v_shared = gl.allocate_shared_memory(gl.bfloat16,(64,BV),u_layout)
    _consume(keys, weights, chunk_offsets, HG, values, gates, initial, states, residuals, final, indices,
             shared, key_shared, h_shared, u_shared, v_shared, T, cu_seqlens,
             H, BV, USE_INITIAL, HAS_INDICES, STATE_ROWS, IS_VARLEN, USE_EXP2,
             SAVE_VALUE, SAVE_FINAL, STATE_VK, SMALL, PREDICTION_KWIDTH,
             WEIGHTED_K_MAJOR, FULL_CHUNKS, USE_MLS)


def _supports_async_wasp(options):
    k, w, u = options['k'], options['w'], options['u']
    gate = options['g']
    initial = options['initial_state']
    indices = options['initial_state_indices']
    lengths = options['cu_seqlens']
    config = options['kernel_cfg'] or {}
    supported = (
        k.ndim == w.ndim == u.ndim == 4 and k.shape[-1] == u.shape[-1] == 128
        and k.shape[:2] == w.shape[:2] == u.shape[:2]
        and w.shape[2:] == (u.shape[2], 128) and k.shape[0] > 0 and k.shape[1] > 0
        and k.shape[2] > 0 and u.shape[2] % k.shape[2] == 0
        and all(tensor.is_cuda and tensor.dtype == torch.bfloat16 and tensor.is_contiguous()
                and tensor.device == k.device for tensor in (k, w, u))
        and gate is not None and gate.shape == u.shape[:3] and gate.dtype == torch.float32
        and gate.device == k.device and gate.is_contiguous()
        and options['gk'] is None and options['chunk_size'] == 64
        and options['transpose_state_layout'] and not options['inplace_final_state']
        and options['null_state_index'] == -1 and config.get('BK', 128) == 128
        and config.get('BV', 64) in (32, 64)
        and config.get('num_warps', 4) == 4 and config.get('num_stages', 2) == 2
        and config.get('prediction_kwidth', 4) in (4, 8)
        and isinstance(config.get('weighted_k_major', False), bool)
        and all(tensor.numel() * tensor.element_size() < 2**31 for tensor in (k, w, u))
        and (initial is None or initial.numel() * initial.element_size() < 2**31)
        and (initial is None or (initial.ndim == 4 and initial.shape[1:] == (u.shape[2], 128, 128)
             and initial.dtype == torch.float32 and initial.device == k.device and initial.is_contiguous()))
        and (indices is None or (initial is not None and indices.ndim == 1
             and indices.dtype in (torch.int32, torch.int64) and indices.is_contiguous()
             and indices.device == k.device))
        and (lengths is None or (k.shape[0] == 1 and lengths.ndim == 1
             and lengths.numel() >= 2 and lengths.dtype in (torch.int32, torch.int64)
             and lengths.device == k.device and lengths.is_contiguous())))
    return supported and arch_info.get_arch(k.device) == 'gfx946'


def _fixed_async_tile_config(tokens, heads):
    # Four value tiles improve occupancy for the measured 32-head workloads.
    # Keep other shapes unchanged; BV32 regresses the 64-head workloads.
    # Partition register quotas are unused by the CTA-wide kernel.
    if heads == 32 and tokens in (2048, 2560, 6656):
        return dict(BV=32, wasp_partition_regs=(64, 192))
    if heads == 8 and tokens >= 28672 and tokens % 64 == 0:
        return dict(BV=32, wasp_partition_regs=(48, 128))
    return dict(BV=64, wasp_partition_regs=(64, 192))


def _measured_async_config(options):
    if not _supports_async_wasp(options):
        return None
    keys, values = options['k'], options['u']
    lengths = options['cu_seqlens']
    # Preserve the historical dispatch envelope. Performance measurements of
    # the retired partition pipeline do not apply to this implementation.
    if (keys.shape[0] != 1 or options['use_exp2']
            or not options['output_final_state']
            or not options['save_new_value']):
        return None
    if lengths is None:
        if (keys.shape[1] % 64 or keys.shape[1] < 2048
                or values.shape[2] < 8):
            return None
    elif (values.shape[2] != 32 or keys.shape[2] != 16
            or keys.shape[1] != 6656 or lengths.numel() != 4):
        return None
    tile = (_fixed_async_tile_config(keys.shape[1], values.shape[2])
            if lengths is None else dict(BV=64, wasp_partition_regs=(64, 192)))
    use_mls = True
    return dict(BK=128, num_warps=4, num_stages=2,
                prediction_kwidth=4, weighted_k_major=True,
                use_mls=use_mls, **tile)


def _try_measured_async(k, w, u, **kwargs):
    bound = _SIGNATURE.bind(k, w, u, **kwargs)
    bound.apply_defaults()
    config = _measured_async_config(bound.arguments)
    if config is None:
        return None
    kwargs['kernel_cfg'] = config
    return chunk_gated_delta_rule_fwd_h_wasp_async(k, w, u, **kwargs)


def chunk_gated_delta_rule_fwd_h_wasp_async(k, w, u, **kwargs):
    bound = _SIGNATURE.bind(k, w, u, **kwargs)
    bound.apply_defaults()
    options = bound.arguments
    config = options['kernel_cfg'] or {}
    if not _supports_async_wasp(options):
        return chunk_gated_delta_rule_fwd_h(k, w, u, **kwargs)
    initial = options['initial_state']
    indices = options['initial_state_indices']
    lengths = options['cu_seqlens']
    gate = options['g']
    batch, tokens = k.shape[:2]
    heads = u.shape[2]
    if lengths is None:
        sequences = batch
        chunks = triton.cdiv(tokens, 64)
        offsets = None
    else:
        sequences = lengths.numel() - 1
        chunk_indices = options['chunk_indices']
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(lengths, 64)
        chunks = chunk_indices.shape[0]
        offsets = prepare_chunk_offsets(lengths, 64)
    if indices is not None and indices.numel() != sequences:
        raise ValueError('initial_state_indices must have one entry per sequence')
    if max(batch * chunks * heads * 16384 * 2, sequences * heads * 16384 * 4) >= 2**31:
        return chunk_gated_delta_rule_fwd_h(k, w, u, **kwargs)
    states = k.new_empty(batch, chunks, heads, 128, 128)
    residuals = torch.empty_like(u) if options['save_new_value'] else None
    final = torch.empty((sequences, heads, 128, 128), device=k.device,
                        dtype=torch.float32) if options['output_final_state'] else None
    block_v = config.get('BV', 64)
    full_chunks = lengths is None and tokens % 64 == 0
    use_mls = (bool(config.get('use_mls', True))
               and (full_chunks or lengths is not None))
    compiler_options = dict(num_warps=4, num_stages=2, use_async_copy=True, wasp_wdra=False)
    chunk_wasp_async_kernel[(128 // block_v, sequences * heads)](
        k, w, u, gate, initial, states, residuals, final, indices, lengths, offsets, tokens,
        H=heads, HG=k.shape[2], BV=block_v, USE_INITIAL=initial is not None,
        STATE_ROWS=0 if initial is None else initial.shape[0], HAS_INDICES=indices is not None,
        IS_VARLEN=lengths is not None, SAVE_VALUE=residuals is not None,
        SAVE_FINAL=final is not None, USE_EXP2=options['use_exp2'],
        STATE_VK=True, SMALL=False, PREDICTION_KWIDTH=config.get('prediction_kwidth', 4),
        WEIGHTED_K_MAJOR=config.get('weighted_k_major', False),
        PARTITION_REGS=tuple(config.get('wasp_partition_regs', (64, 192))),
        FULL_CHUNKS=full_chunks, USE_MLS=use_mls,
        **compiler_options)
    return states, residuals, final
