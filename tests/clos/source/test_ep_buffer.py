"""Global Clos UDMA checks for the public V2.6 EPBuffer.

CPU: python -m pytest tests/clos/source/test_ep_buffer.py -q
NPU: python tests/clos/source/test_ep_buffer.py --ep-size 2
Run the device entry with the installed wheel and CANN/SHMEM environment.
"""

import argparse
from inspect import signature
import os
from pathlib import Path
import sys

if __name__ in ("__main__", "__mp_main__"):
    import torch

    # Like the V2 launcher, load the shared reference without shadowing the wheel.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import common as golden
else:
    import pytest

    torch = pytest.importorskip("torch")
    from tests.clos import common as golden

from deep_ep import EPBuffer, get_logical_domain_size, get_physical_domain_size
from deep_ep.backends.direct.api import EPBuffer as DirectEPBuffer, ElasticBuffer


def _host_buffer():
    # Direct's argument checks run before any native call or stream allocation.
    buf = object.__new__(DirectEPBuffer)
    buf._destroyed, buf._native, buf._failed_event_tensors = False, object(), None
    buf.explicitly_destroy, buf.use_fp8_dispatch = True, False
    return buf


def test_direct_defaults():
    assert "num_cpu_bytes" not in signature(DirectEPBuffer).parameters
    assert signature(DirectEPBuffer).parameters["sl_idx"].default is None
    assert signature(ElasticBuffer).parameters["sl_idx"].default == 3
    assert signature(DirectEPBuffer.dispatch).parameters["do_handle_copy"].default is False
    assert signature(ElasticBuffer.dispatch).parameters["do_handle_copy"].default is True
    for method in (DirectEPBuffer.dispatch, DirectEPBuffer.combine):
        params = list(signature(method).parameters)
        start = params.index("previous_event")
        assert params[start : start + 3] == ["previous_event", "async_with_compute_stream", "allocate_on_comm_stream"]
        assert "previous_event_before_epilogue" not in params

    buf = _host_buffer()
    buf.num_ranks, buf.num_device_aiv, buf.prefer_overlap_with_compute = 8, 64, True
    for read, write in ((0, 0), (0, 100), (50, 0)):
        expected = buf.get_theoretical_num_sms(
            256, 8, nvlink_gbs=2000, sm_read_gbs=read or 200, sm_write_gbs=write or 50
        )
        assert buf.get_theoretical_num_sms(256, 8, nvlink_gbs=2000, sm_read_gbs=read, sm_write_gbs=write) == expected
    assert buf.get_theoretical_num_qps(32) == 0


def test_unsupported_options():
    buf = _host_buffer()
    for asynchronous in (False, True):
        with pytest.raises(NotImplementedError, match="defer_epilogue"):
            buf.dispatch(None, defer_epilogue=True, async_with_compute_stream=asynchronous)
        with pytest.raises(NotImplementedError, match="defer_epilogue"):
            buf.combine(None, None, defer_epilogue=True, async_with_compute_stream=asynchronous)
    with pytest.raises(NotImplementedError, match="use_fp32_output"):
        buf.combine(None, None, use_fp32_output=True)
    with pytest.raises(ValueError, match="do_handle_copy"):
        buf.dispatch(None, do_handle_copy=True)
    with pytest.raises(NotImplementedError, match="expert stats"):
        buf.dispatch(
            None, cumulative_local_expert_recv_stats=torch.zeros(32, dtype=torch.int32), allocate_on_comm_stream=True
        )
    with pytest.raises(NotImplementedError, match="zero padding"):
        buf.dispatch(None, do_zero_padding=True)
    with pytest.raises(NotImplementedError, match="TMA"):
        buf.dispatch(None, use_tma_aligned_col_major_sf=True)


def test_handle_and_sync_guards():
    from deep_ep.backends.direct import ep

    buf = _host_buffer()
    buf.num_ranks, buf.num_max_tokens_per_rank, buf.hidden, buf.num_topk = 2, 1, 128, 2
    x = torch.zeros((1, 128), dtype=torch.bfloat16)
    idx = torch.tensor([[0, 1]], dtype=ep.topk_idx_t)
    with pytest.raises(NotImplementedError, match="do_cpu_sync=True"):
        buf.dispatch(x, idx, num_experts=4, do_expand=True, do_cpu_sync=False, allocate_on_comm_stream=True)
    with pytest.raises(ValueError, match="allocate_on_comm_stream"):
        buf.dispatch(x, idx, previous_event=object.__new__(ep.EventHandle))

    handle = object.__new__(ep.EPHandle)
    handle._buffer_token = buf._handle_token = object()
    handle.topk_idx, handle.do_expand = idx, False
    handle._topk_idx_state = ep._topk_idx_state(idx)
    with pytest.raises(ValueError, match="CPU sync"):
        buf.dispatch(x, handle=handle, do_cpu_sync=True, allocate_on_comm_stream=True)
    idx[0, 0] = -1
    with pytest.raises(ValueError, match="topk_idx changed"):
        buf.dispatch(x, handle=handle, allocate_on_comm_stream=True)
    with pytest.raises(ValueError, match="topk_idx changed"):
        buf.combine(x, handle)


def _case(ep_size, dtype):
    args = argparse.Namespace(
        ep_size=ep_size,
        dtype=dtype,
        num_tokens=129,
        hidden=5632,
        num_topk=8,
        experts_per_rank=32,
        num_aiv=32,
        seed=20260823,
        expert_alignment=1,
    )
    # Seed the shared reference's per-source routes before it computes any layouts.
    # Reserve expert 0 for a hotspot, 1 for exactly three rows, and the last for zero rows.
    width = args.experts_per_rank
    for src in range(ep_size):
        idx = golden._make_topk_idx(src, args)
        local = idx % width
        idx[(local < 3) | (local == width - 1)] = -1
        peer = ((src + 1) % ep_size) * width
        idx[::2, 0] = 0
        idx[:, 1] = peer + 2
        idx[:, 2] = -1
        idx[:3, 2] = peer + 1
    return args


def _wait(result, asynchronous):
    event = result[-1]
    assert (event.event is not None) == asynchronous
    if asynchronous:
        event.current_stream_wait(release_handle=True)
        assert event.extra_tensors is None
    return result


def _check_dispatch(result, ref, expanded, weight_factor):
    recv, indices, weights, handle, _ = result
    assert handle.num_recv_tokens == ref["recv_src_idx"].numel()
    assert handle.num_recv_tokens_per_expert_list == ref["expert_counts"].tolist()
    if expanded:
        layout = golden._permute_reference(
            ref["recv_x"], ref["recv_topk_idx"], ref["recv_topk_weights"], ref["expert_counts"]
        )
        assert indices is None
        expected, expected_weights = layout["expanded_x"], layout["expanded_topk_weights"]
        assert handle.num_expanded_tokens == golden._x_tensor(expected).size(0)
    else:
        # V2.6 retains the receiver indices even on an unweighted cache hit.
        golden._assert_equal("recv_topk_idx", indices, ref["recv_topk_idx"])
        expected, expected_weights = ref["recv_x"], ref["recv_topk_weights"]
    if isinstance(expected, tuple):
        payload, scales = recv
        assert payload.dtype == expected[0].dtype and payload.stride() == expected[0].stride()
        assert scales.stride() == expected[1].stride()
        # torch.equal does not support FP8 on every CPU build.
        golden._assert_equal("FP8 bytes", payload.cpu().view(torch.uint8), expected[0].view(torch.uint8))
        golden._assert_equal("FP8 scales", scales, expected[1])
    else:
        golden._assert_equal("dispatch payload", recv, expected)
    if weight_factor is None:
        assert weights is None
    else:
        golden._assert_equal("dispatch weights", weights, expected_weights * weight_factor)


def _combine_reference(rank, args, expanded, delta, bias0, bias1):
    if not expanded:
        return golden._combine_reference(rank, args, bias0, bias1, delta=delta)
    # As in bench_v2_bandwidth, unpermute rounds each rank's subtotal to BF16.
    routes = golden._make_topk_idx(rank, args)
    source = golden._dequantize_x(golden._make_dispatch_x(rank, args, delta), torch.bfloat16)
    total = torch.zeros_like(source, dtype=torch.float32)
    for bias in (bias0, bias1):
        if bias is not None:
            total += bias.float()
    for peer in range(args.ep_size):
        hits = (routes // args.experts_per_rank == peer).sum(1, keepdim=True)
        total += (source.float() * hits).to(torch.bfloat16).float()
    return total.to(torch.bfloat16), golden._make_weights(rank, args).masked_fill(routes == -1, 0)


def _check_combine(buf, result, rank, args, expanded, *, cached=False):
    recv, _, weights, handle, _ = result
    owned = golden._dequantize_x(recv, torch.bfloat16).clone()
    for count in (0,) if cached else (0, 1, 2):
        shape = (args.num_tokens, args.hidden)
        bias0 = torch.full(shape, 0.5, dtype=torch.bfloat16) if count else None
        bias1 = torch.full(shape, 1.25, dtype=torch.bfloat16) if count == 2 else None
        bias = None if not count else bias0.to("npu")
        if count == 2:
            bias = (bias, bias1.to("npu"))
        expected, expected_weights = _combine_reference(rank, args, expanded, float(cached), bias0, bias1)
        for weighted in (False, True):
            options = {"defer_epilogue": False, "use_fp32_output": False} if count else {}
            out, out_weights, _ = _wait(
                buf.combine(
                    owned,
                    handle,
                    topk_weights=weights if weighted else None,
                    bias=bias,
                    async_with_compute_stream=weighted,
                    **options,
                ),
                weighted,
            )
            golden._assert_equal("BF16 combine", out, expected)
            if weighted:
                golden._assert_equal("combined weights", out_weights, expected_weights * (2 if cached else 1))
            else:
                assert out_weights is None


def _check_layout(buf, rank, args, expanded):
    idx = golden._make_topk_idx(rank, args).to("npu")
    weights = golden._make_weights(rank, args).to("npu")
    x = golden._to_npu(golden._make_dispatch_x(rank, args))
    ref = golden._dispatch_reference(rank, args)
    fresh = _wait(
        buf.dispatch(x, idx, weights, num_experts=args.ep_size * args.experts_per_rank, do_expand=expanded), False
    )
    handle = fresh[3]
    assert handle.topk_idx is idx and handle.do_expand == expanded
    _check_dispatch(fresh, ref, expanded, 1)
    _check_combine(buf, fresh, rank, args, expanded)

    changed = golden._to_npu(golden._make_dispatch_x(rank, args, delta=1))
    replay_ref = golden._dispatch_reference(rank, args, delta=1)
    for weighted in (False, True):
        replay = _wait(
            buf.dispatch(
                changed,
                handle=handle,
                topk_weights=weights * 2 if weighted else None,
                do_expand=expanded,
                do_cpu_sync=False,
                async_with_compute_stream=weighted,
                defer_epilogue=False,
            ),
            weighted,
        )
        assert replay[3] is handle
        _check_dispatch(replay, replay_ref, expanded, 2 if weighted else None)
        if weighted:
            _check_combine(buf, replay, rank, args, expanded, cached=True)
    _check_dispatch(fresh, ref, expanded, 1)


def _check_alignment(buf, rank, args):
    idx = golden._make_topk_idx(rank, args).to("npu")
    x = golden._make_x(rank, args).to("npu")
    actual = golden._dispatch_reference(rank, args)["expert_counts"]
    aligned = (actual + 7) // 8 * 8
    assert actual[1] == 3 and aligned[1] == 8 and actual[-1] == 0
    recv, _, _, handle, _ = buf.dispatch(
        x, idx, num_experts=args.ep_size * args.experts_per_rank, do_expand=True, expert_alignment=8
    )
    # Padded rows have no defined values when do_zero_padding is disabled.
    assert handle.num_recv_tokens_per_expert_list == aligned.tolist()
    assert recv.size(0) == int(aligned.sum())
    cached, _, _, _, _ = buf.dispatch(x, handle=handle, do_expand=True)
    assert cached.shape == recv.shape
    golden._assert_equal("raw expert counts", handle.num_unaligned_recv_tokens_per_expert, actual)


def _check_events(buf, rank, args):
    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    with torch.npu.stream(producer):
        x = golden._make_x(rank, args).to("npu")
        idx = golden._make_topk_idx(rank, args).to("npu")
        ready = buf.capture()
    result = buf.dispatch(
        x,
        idx,
        num_experts=args.ep_size * args.experts_per_rank,
        do_cpu_sync=False,
        previous_event=ready,
        allocate_on_comm_stream=True,
        async_with_compute_stream=True,
    )
    with torch.npu.stream(consumer):
        recv, indices, _, handle, _ = _wait(result, True)
        owned = recv.clone()
        saved_indices = indices.clone()
        ready = buf.capture()
    # Exercise positional arguments following previous_event as well.
    combined = buf.combine(owned, handle, None, None, 0, 0, ready, True, True)
    with torch.npu.stream(producer):
        output, _, _ = _wait(combined, True)
        saved = output.clone()
    producer.synchronize()
    ref = golden._dispatch_reference(rank, args)
    count = ref["recv_src_idx"].numel()
    assert recv.size(0) == args.num_tokens * args.ep_size
    golden._assert_equal("capacity payload", owned[:count], ref["recv_x"])
    golden._assert_equal("capacity indices", saved_indices[:count], ref["recv_topk_idx"])
    golden._assert_equal("cross-stream combine", saved, golden._combine_reference(rank, args)[0])


def _run_rank(rank, options, dtype):
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    device = options.first_device + rank
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(device), WORLD_SIZE=str(options.ep_size))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", init_method=options.dist_init_method, rank=rank, world_size=options.ep_size)
    group = dist.group.WORLD
    args = _case(options.ep_size, dtype)
    fp8 = dtype == "fp8"
    capacity = EPBuffer.get_buffer_size_hint(
        group, args.num_tokens, args.hidden, args.num_topk, fp8, machine_type="global_clos"
    )
    common = dict(machine_type="global_clos", explicitly_destroy=True, shmem_ip_port=options.shmem_ip_port)
    if fp8:
        buf = EPBuffer(
            group=group,
            num_bytes=capacity,
            num_max_tokens_per_rank=args.num_tokens,
            hidden=args.hidden,
            num_topk=args.num_topk,
            use_fp8_dispatch=True,
            sl_idx=None,
            **common,
        )
    else:
        buf = EPBuffer(group, capacity, args.num_tokens, args.hidden, args.num_topk, False, 0, **common)
    assert buf.machine_type == "global_clos" and buf.transport == "udma"
    assert buf.sl_idx is None and buf.num_lb_bytes == 0
    assert (buf.num_max_tokens_per_rank, buf.hidden, buf.num_topk, buf.use_fp8_dispatch) == (
        args.num_tokens,
        args.hidden,
        args.num_topk,
        fp8,
    )
    assert get_physical_domain_size(buf) == get_logical_domain_size(buf) == (1, args.ep_size)
    buf.barrier()
    for expanded in (False, True):
        _check_layout(buf, rank, args, expanded)
    if not fp8:
        _check_alignment(buf, rank, args)
        _check_events(buf, rank, args)
    # As in V2, avoid entering another collective teardown on a failed rank.
    dist.barrier(device_ids=[device])
    buf.destroy()
    dist.destroy_process_group()
    print(f"EPBUFFER_PASSED rank={rank} dtype={dtype}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-size", type=int, default=2)
    parser.add_argument("--first-device", type=int, default=0)
    parser.add_argument("--dist-init-method", default="tcp://127.0.0.1:29500")
    parser.add_argument("--shmem-ip-port", default=None)
    parser.add_argument("--dtype", choices=("bf16", "fp8", "both"), default="both")
    options = parser.parse_args()
    if options.ep_size < 2:
        parser.error("--ep-size must be at least 2")
    for dtype in ("bf16", "fp8") if options.dtype == "both" else (options.dtype,):
        torch.multiprocessing.spawn(_run_rank, args=(options, dtype), nprocs=options.ep_size, join=True)


if __name__ == "__main__":
    main()
