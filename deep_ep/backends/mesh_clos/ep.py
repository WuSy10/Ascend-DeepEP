# Copyright (c) 2026, Lu Lu

# API signatures adapted from DeepSeek DeepEP. See third-party/deepseek-deepep.LICENSE.
"""V2.6 expanded dispatch and combine for the Mesh+Clos runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, Union

from ..._compat import keyword_aliases
from ..._machine import HandleSelector
from ..._native import _unavailable, dispatch_jit_enabled, npu_api, require_native
from ..._runtime import Runtime, rank_and_world, runtime_of, warn_unclosed
from ...utils.api_statistics import initialize_api_statistics, record_native
from ...utils.event import EventHandle, EventOverlap
from ._elastic_layout import (
    combine_layout,
    dispatch_layout,
    elastic_size_hint,
    integer,
    validate_hidden,
    workspace_layout,
)

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist


_LL_WORLD_SIZES = (16, 32, 64, 128, 256)
_LL_WORKSPACE_BYTES = 8 << 30
_PERSISTENT = (
    "server_mask",
    "dst",
    "forward_list",
    "forward_counts",
    "backward_list",
    "backward_counts",
    "chunk_ranges",
    "chunk_masks",
    "rank_rows",
    "gather_rows",
    "expert_totals",
    "weight_return_meta",
)


def _physical_domain_size(num_ranks: int) -> Tuple[int, int]:
    _unavailable("EPBuffer.get_physical_domain_size")


def _logical_domain_size(num_ranks: int, allow_hybrid_mode: Optional[bool] = None) -> Tuple[int, int]:
    _unavailable("EPBuffer.get_logical_domain_size")


def _routing_state(tensor):
    # Borrowed inference tensors have no version counter. Their contents must stay unchanged.
    return id(tensor), tensor.data_ptr(), None if tensor.is_inference() else tensor._version


def _collective_check(runtime, error, signature, operation, phase=0, *, force=False):
    """Exchange fixed-size records for debug checks, route validation or JIT preparation."""
    if runtime.group is None or not (runtime.debug_collectives or force):
        if error is not None:
            raise error
        return
    import torch
    import torch.distributed as dist

    width = 14
    if len(signature) > width:
        error = error or ValueError(f"{operation} preflight signature exceeds {width} fields")
    signature = [] if error is not None else signature
    values = [int(error is not None), {"Notify": 0, "Dispatch": 1, "Combine": 2}[operation], phase, len(signature)]
    values += [*signature, *([0] * (width - len(signature)))]
    device = f"npu:{runtime.device}" if str(dist.get_backend(runtime.group)) == "hccl" else "cpu"
    with torch.inference_mode(False), torch.no_grad():
        local = torch.tensor(values, dtype=torch.int64, device=device)
        peers = torch.empty((runtime.world_size, len(values)), dtype=local.dtype, device=local.device)
    dist.all_gather(list(peers.unbind(0)), local, group=runtime.group)
    gathered = peers.cpu().tolist()
    if any(row[1:3] != gathered[0][1:3] for row in gathered):
        raise ValueError(f"{operation} preflight: ranks disagree on operation or call order")
    failed = [rank for rank, row in enumerate(gathered) if row[0]]
    if failed:
        raise ValueError(f"{operation} preflight failed on ranks {failed}: {error or 'see the failing rank log'}")
    if any(row[3:] != gathered[0][3:] for row in gathered):
        raise ValueError(f"{operation} ranks disagree on call parameters or configured capacity")


def _check_ht_routes(runtime):
    """Check deferred QP0 routes under notify_lock before HT Dispatch. Cache only group-wide success."""
    if not getattr(runtime, "ht_route_check_pending", False):
        return
    # A failed launch may have left peers unable to join another preflight.
    if runtime.notify_failed:
        raise RuntimeError("A previous communication launch failed; restart the distributed job")
    error = None
    try:
        runtime.native.check_ht_routes()
    except Exception as exc:
        error = exc
    _collective_check(runtime, error, [], "Dispatch", phase=3, force=True)
    runtime.ht_route_check_pending = False


def _payload_empty(shape, *, dtype, device):
    import torch

    # PTA page_size:1g applies to the large pool. Preserve normal tensor
    # stream/lifetime ownership while keeping payloads out of the small pool.
    count = 1
    for size in shape:
        count *= size
    itemsize = torch.empty(0, dtype=dtype).element_size()
    storage = torch.empty(max(count, (2 << 20) // itemsize), dtype=dtype, device=device)
    return storage[:count].view(shape)


class EPHandle(metaclass=HandleSelector):
    """Routing metadata owner; metadata_only distinguishes notify from payload dispatch."""

    def __init__(
        self,
        do_expand: bool,
        num_experts: int,
        expert_alignment: int,
        num_max_tokens_per_rank: int,
        num_sms: int,
        topk_idx: torch.Tensor,
        num_recv_tokens: int,
        num_expanded_tokens: int,
        num_recv_tokens_per_expert_list: list,
        psum_num_recv_tokens_per_scaleup_rank: torch.Tensor,
        psum_num_recv_tokens_per_expert: torch.Tensor,
        num_unaligned_recv_tokens_per_expert: torch.Tensor,
        recv_src_metadata: torch.Tensor,
        dst_buffer_slot_idx: torch.Tensor,
        token_metadata_at_forward: Optional[torch.Tensor] = None,
        channel_linked_list: Optional[torch.Tensor] = None,
    ):
        if topk_idx is None:
            raise ValueError("topk_idx must not be None")
        self.do_expand = do_expand
        self.num_experts = num_experts
        self.expert_alignment = expert_alignment
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_compute_units = num_sms
        self.topk_idx = topk_idx
        self.num_recv_tokens = num_recv_tokens
        self.num_expanded_tokens = num_expanded_tokens
        self.num_recv_tokens_per_expert_list = num_recv_tokens_per_expert_list
        self.psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank
        self.psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert
        self.num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert
        self.recv_src_metadata = recv_src_metadata
        self.dst_buffer_slot_idx = dst_buffer_slot_idx
        self.token_metadata_at_forward = token_metadata_at_forward
        self.channel_linked_list = channel_linked_list
        self.cached_recv_src_metadata_before_sort = None
        self.is_low_latency = False
        self.token_type = None
        self.destination_index = None
        self.relay_read_index = None
        self.source_mask = None
        self.source_weights = None
        self.send_counts = None
        self.expert_recv_counts = None
        self.server_mask = None
        self.dst = None
        self.forward_list = None
        self.forward_counts = None
        self.backward_list = None
        self.backward_counts = None
        self.chunk_ranges = None
        self.chunk_masks = None
        self.rank_rows = None
        self.gather_rows = None
        self.expert_totals = None
        self.weight_return_meta = None
        self.dispatch_dst = None
        self.address_stride = None
        self.rank = None
        self.world_size = None
        self.num_tokens = None
        self.num_topk = None
        self.chunk_tokens = None
        self.trace = None
        self.hidden = None
        self.metadata_only = True
        self.metadata_version = 7
        self._buffer_token = None
        self._routing_versions = {}
        self._gather_stride = None
        self._combine_layout_cache = None
        self._dispatch_layout_cache = {}

    def _validate_routing(self):
        for name, state in self._routing_versions.items():
            tensor = getattr(self, name, None)
            if id(tensor) != state[0] or _routing_state(tensor) != state:
                raise ValueError(f"Cached routing was modified: {name}")

    @property
    def num_sms(self):
        """The saved AIV count; the upstream name does not change its unit."""
        return self.num_compute_units

    @num_sms.setter
    def num_sms(self, value):
        self.num_compute_units = value

    @property
    def num_channels(self) -> int:
        return self.num_sms


class EPBuffer:
    """Own one Mesh+Clos MTE/UDMA session for expanded expert routing."""

    def __init__(
        self,
        group: Optional[dist.ProcessGroup] = None,
        num_bytes: Optional[int] = None,
        num_max_tokens_per_rank: int = 0,
        hidden: int = 0,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        lb_allocation_plan_or_num_bytes: int = 0,
        deterministic: bool = False,
        allow_hybrid_mode: bool = True,
        allow_multiple_reduction: bool = True,
        prefer_overlap_with_compute: bool = True,
        sl_idx: Optional[int] = None,
        num_allocated_qps: int = 0,
        num_cpu_timeout_secs: int = 300,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        bootstrap: str = "default",
        combine_only: bool = False,
        use_1g_huge_pages: bool = True,
        debug_collectives: bool = False,
        machine_type: str = "auto",
        rootinfo_path: Optional[str] = None,
    ) -> None:
        """Initialize Mesh+Clos with a process group or explicit rank and world_size.

        MPI bootstrap requires explicit ranks. Debug collectives require a group.
        With a group, ranks check first-use JIT preparation and pending cross-host routes together.
        All ranks must explicitly destroy their buffers in the same order.
        """
        require_native("EPBuffer.__init__")
        if type(lb_allocation_plan_or_num_bytes) is not int or lb_allocation_plan_or_num_bytes != 0:
            raise NotImplementedError("Mesh+Clos does not support load balancing")
        if explicitly_destroy is not True:
            raise NotImplementedError("Mesh+Clos requires explicitly_destroy=True")
        if deterministic is not False or prefer_overlap_with_compute is not True:
            raise NotImplementedError("Mesh+Clos requires deterministic=False and prefer_overlap_with_compute=True")
        if allow_hybrid_mode is not True or allow_multiple_reduction is not True:
            raise NotImplementedError("Mesh+Clos requires allow_hybrid_mode=True and allow_multiple_reduction=True")
        if sl_idx is not None and (type(sl_idx) is not int or sl_idx != 3):
            raise NotImplementedError("Mesh+Clos accepts sl_idx=None or the V2 default 3")
        if type(num_gpu_timeout_secs) is not int or num_gpu_timeout_secs != 100:
            raise NotImplementedError("Mesh+Clos requires num_gpu_timeout_secs=100")
        if type(num_allocated_qps) is not int or num_allocated_qps not in (0, 6):
            raise NotImplementedError("Mesh+Clos requires num_allocated_qps=0/6")
        if type(use_fp8_dispatch) is not bool:
            raise TypeError("use_fp8_dispatch must be bool")
        integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 0, 16384)
        integer("num_topk", num_topk, 0, 16)
        integer("hidden", hidden, 0, 7168)
        if hidden:
            validate_hidden(hidden, use_fp8_dispatch)
        if num_bytes is None:
            if not num_max_tokens_per_rank or not num_topk or not hidden:
                raise NotImplementedError("Pass num_bytes or provide token/topk bounds and hidden")
            if group is None:
                # Validate the explicit rank and world size before sizing the HT workspace.
                _, world = rank_and_world(group, rank, world_size)
                rows = min(world, 4) * num_max_tokens_per_rank * num_topk
                num_bytes = elastic_size_hint(
                    world, num_max_tokens_per_rank, num_topk, 1024, rows, rows, use_fp8_dispatch, hidden
                )
            else:
                num_bytes = EPBuffer.get_buffer_size_hint(
                    group, num_max_tokens_per_rank, hidden, num_topk, use_fp8_dispatch
                )
        self.group = group
        self.num_bytes = num_bytes
        self.num_lb_bytes = 0
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_topk = num_topk
        self.use_fp8_dispatch = use_fp8_dispatch
        self.deterministic = deterministic
        self.allow_hybrid_mode = allow_hybrid_mode
        self.allow_multiple_reduction = allow_multiple_reduction
        self.prefer_overlap_with_compute = prefer_overlap_with_compute
        self.sl_idx = sl_idx
        self.num_allocated_qps = num_allocated_qps
        self.num_cpu_timeout_secs = num_cpu_timeout_secs
        self.num_gpu_timeout_secs = num_gpu_timeout_secs
        self.explicitly_destroy = explicitly_destroy
        self._handle_token = object()
        self._runtime = Runtime(
            group,
            num_bytes,
            num_cpu_timeout_secs,
            udma=True,
            rank=rank,
            world_size=world_size,
            bootstrap=bootstrap,
            combine_only=combine_only,
            use_1g_huge_pages=use_1g_huge_pages,
            debug_collectives=debug_collectives,
        )
        self.rank_idx = self.rank = self._runtime.rank
        self.group_size = self.num_ranks = self._runtime.world_size
        initialize_api_statistics()

    def __del__(self):
        warn_unclosed(self)

    def destroy(self) -> None:
        """Collectively release the SHMEM runtime on its creating device."""
        require_native("EPBuffer.destroy")
        runtime_of(self).close()

    @staticmethod
    def get_buffer_size_hint(
        group: dist.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        allow_hybrid_mode: bool = True,
        allow_multiple_reduction: bool = True,
        *,
        world_size: Optional[int] = None,
        machine_type: str = "auto",
        rootinfo_path: Optional[str] = None,
    ) -> int:
        """Estimate the HT SHMEM workspace for 1024 experts.

        Each half reserves min(world_size, 4) * num_max_tokens_per_rank * num_topk rows.
        Dispatch includes weights and optional FP8 scales in the first half. Combine
        uses BF16 expert and gateway rows in the second half of the workspace.
        Heavier skew requires explicit num_bytes. Dispatch checks actual counts
        before payload launch. LL requires num_bytes=8 << 30 at construction.
        """
        require_native("EPBuffer.get_buffer_size_hint")
        validate_hidden(hidden, use_fp8_dispatch)
        if allow_hybrid_mode is not True or allow_multiple_reduction is not True:
            raise NotImplementedError("Dispatch sizing supports only default algorithm options")
        _, world = rank_and_world(group, 0 if group is None else None, world_size)
        return elastic_size_hint(
            world,
            num_max_tokens_per_rank,
            num_topk,
            1024,
            min(world, 4) * num_max_tokens_per_rank * num_topk,
            min(world, 4) * num_max_tokens_per_rank * num_topk,
            use_fp8_dispatch,
            hidden,
        )

    def barrier(
        self,
        wait_comm_stream: bool = True,
        with_cpu_sync: bool = False,
        sequential: bool = True,
        context_idx: Optional[int] = None,
    ) -> None:
        """Require with_cpu_sync=True, sequential=True and context_idx=None.

        The runtime synchronizes both streams regardless of wait_comm_stream.
        """
        require_native("EPBuffer.barrier")
        if context_idx is not None:
            raise NotImplementedError("Mesh+Clos only supports the default communication context")
        if type(wait_comm_stream) is not bool or with_cpu_sync is not True or sequential is not True:
            raise NotImplementedError("Only the host-synchronous sequential barrier is implemented")
        runtime_of(self).barrier()

    @staticmethod
    def capture() -> EventHandle:
        """Capture a real event on the current framework stream."""
        require_native("EPBuffer.capture")
        from ...utils.event import EventHandle

        return EventHandle()

    def get_comm_stream(self) -> torch.Stream:
        """Return the live framework communication stream."""
        require_native("EPBuffer.get_comm_stream")
        runtime = runtime_of(self)
        runtime.ensure_alive()
        return runtime.stream

    def get_physical_domain_size(self) -> Tuple[int, int]:
        """Declare EPBuffer.get_physical_domain_size; execution is not implemented."""
        _unavailable("EPBuffer.get_physical_domain_size")

    def get_logical_domain_size(self, allow_hybrid_mode: Optional[bool] = None) -> Tuple[int, int]:
        """Declare EPBuffer.get_logical_domain_size; execution is not implemented."""
        _unavailable("EPBuffer.get_logical_domain_size")

    def get_theoretical_num_sms(
        self,
        num_experts: int,
        num_topk: int,
        num_scaleout_topk: int = 0,
        rdma_gbs: float = 0,
        nvlink_gbs: float = 0,
        sm_read_gbs: float = 0,
        sm_write_gbs: float = 0,
    ) -> int:
        """Declare EPBuffer.get_theoretical_num_sms; execution is not implemented."""
        _unavailable("EPBuffer.get_theoretical_num_sms")

    def get_theoretical_num_qps(self, num_sms: int) -> int:
        """Declare EPBuffer.get_theoretical_num_qps; execution is not implemented."""
        _unavailable("EPBuffer.get_theoretical_num_qps")

    def _notify_low_latency(self, indices: torch.Tensor, num_experts: int) -> Optional[int]:
        """Return exact expanded rows using the existing EP group, or None."""
        runtime = runtime_of(self)
        if runtime.group is None:
            return None
        import torch
        import torch.distributed as dist

        if dist.get_rank(runtime.group) != runtime.rank or dist.get_world_size(runtime.group) != runtime.world_size:
            raise ValueError("LL count group must match the buffer EP rank order")
        backend = str(dist.get_backend(runtime.group))
        if backend not in ("hccl", "gloo"):
            raise NotImplementedError("LL counts require the existing HCCL or Gloo EP group")
        ids = indices.reshape(-1)
        valid = (ids >= 0) & (ids < num_experts)
        destinations = torch.where(valid, ids // (num_experts // runtime.world_size), 0)
        counts = torch.zeros(runtime.world_size, dtype=torch.int32, device=indices.device)
        counts.scatter_add_(0, destinations.to(torch.int64), valid.to(torch.int32))
        if backend == "gloo":
            counts = counts.cpu()
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=runtime.group)
        return int(counts[runtime.rank].item())

    @staticmethod
    def _upload_low_latency(data: bytes, device: torch.device) -> torch.Tensor:
        """Upload immutable ABI bytes using allocator-owned pinned Host storage."""
        import torch

        source = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        pinned = torch.empty(source.shape, dtype=torch.uint8, pin_memory=True)
        pinned.copy_(source)
        return pinned.to(device=device, non_blocking=True)

    def _low_latency_plan(self, x, topk_idx, topk_weights, num_experts, capacity):
        """Check only Host metadata before selecting LL; never read routes."""
        import torch

        runtime = runtime_of(self)
        hidden, scales = x if isinstance(x, tuple) and len(x) == 2 else (x, None)
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
            return None
        b, h = hidden.shape
        if (
            type(capacity) is not int
            or not b <= capacity <= 256
            or runtime.world_size not in _LL_WORLD_SIZES
            or topk_weights is None
        ):
            return None
        if hidden.dtype not in (torch.bfloat16, torch.float16, torch.float8_e4m3fn):
            return None
        if not isinstance(topk_idx, torch.Tensor) or topk_idx.ndim != 2:
            return None
        k = topk_idx.shape[1]
        if type(num_experts) is not int or num_experts < runtime.world_size or num_experts % runtime.world_size:
            return None
        if (self.hidden and h != self.hidden) or (self.num_topk and k != self.num_topk):
            return None
        if hidden.dtype == torch.float8_e4m3fn:
            if (
                not isinstance(scales, torch.Tensor)
                or scales.dtype not in (torch.int32, torch.float32)
                or tuple(scales.shape) != (b, (h + 127) // 128)
            ):
                return None
        elif scales is not None:
            return None
        for value, dtype, shape in (
            (hidden, hidden.dtype, (b, h)),
            (topk_idx, torch.int64, (b, k)),
            (topk_weights, torch.float32, (b, k)),
        ):
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != dtype
                or tuple(value.shape) != shape
                or not value.is_contiguous()
            ):
                return None
        if scales is not None and not scales.is_contiguous():
            return None
        return require_native("EPBuffer.dispatch").low_latency_layout(
            runtime.world_size, b, h, k, num_experts, str(hidden.dtype).removeprefix("torch.")
        )

    def _dispatch_low_latency(self, x, topk_idx, topk_weights, num_experts, capacity, do_cpu_sync, plan):
        import torch

        runtime = runtime_of(self)
        native, npu = require_native("EPBuffer.dispatch"), npu_api()
        hidden, scales = x if isinstance(x, tuple) else (x, None)
        b, h = hidden.shape
        k = topk_idx.shape[1]
        dtype = str(hidden.dtype).removeprefix("torch.")
        with runtime.notify_lock:
            if runtime.notify_failed:
                raise RuntimeError("A previous communication launch failed; restart the distributed job")
            first = runtime.low_latency_comm_args is None
            preload = first and dispatch_jit_enabled(native) and not getattr(native, "shmem_dynamic_meta", False)
            prepare_table = first and runtime.cross_host
            error, pending = None, None
            try:
                # The address table is cached, but each call can supply new tensors.
                device = runtime.stream.device
                for value in (hidden, topk_idx, topk_weights, scales):
                    if value is not None and value.device != device:
                        raise ValueError(f"LL Dispatch inputs must be on the buffer NPU ({device}), got {value.device}")
                if preload:
                    from ..._jit import preload_mesh

                    preload_mesh(native, low_latency=True)
                if prepare_table:
                    # Each rank builds its own MTE address table and queues the upload.
                    # Cache it only after all ranks report success. The addresses stay local.
                    with npu.stream(runtime.stream):
                        table = native.low_latency_comm_args(runtime.native)
                        pending = self._upload_low_latency(table, device)
            except Exception as exc:
                error = exc
            if preload or prepare_table:
                _collective_check(runtime, error, [], "Dispatch", phase=2, force=True)
            elif error is not None:
                raise error
            if pending is not None:
                runtime.low_latency_comm_args = pending
            producer = EventHandle()
            with npu.stream(runtime.stream):
                producer.current_stream_wait()
                for value in (hidden, topk_idx, topk_weights, scales):
                    if value is not None:
                        value.record_stream(runtime.stream)
                # Every allocation is kept alive on error after the first collective.
                retained = (hidden, topk_idx, topk_weights) + (() if scales is None else (scales,))
                runtime.notify_inflight = retained
                try:
                    rows = self._notify_low_latency(topk_idx, num_experts) if do_cpu_sync is not False else None
                    c = plan["capacity_rows"]
                    output_rows = (
                        runtime.world_size * capacity * min(k, num_experts // runtime.world_size) if rows is None else c
                    )
                    if runtime.low_latency_comm_args is None:
                        runtime.low_latency_comm_args = self._upload_low_latency(
                            native.low_latency_comm_args(runtime.native), hidden.device
                        )
                    tensors = {
                        "input": hidden,
                        "indices": topk_idx.to(torch.int32),
                        "weights": topk_weights,
                        "scales": scales,
                        "output": torch.empty((output_rows, h), dtype=hidden.dtype, device=hidden.device),
                        "output_scales": torch.empty(
                            (output_rows, (h + 127) // 128), dtype=scales.dtype, device=hidden.device
                        )
                        if scales is not None
                        else None,
                        "expert_recv_counts": torch.empty(
                            (num_experts // runtime.world_size,), dtype=torch.int64, device=hidden.device
                        ),
                        "send_counts": torch.empty((num_experts,), dtype=torch.int32, device=hidden.device),
                        "token_type": torch.empty((c,), dtype=torch.int32, device=hidden.device),
                        "destination_index": torch.empty((c, 3), dtype=torch.int32, device=hidden.device),
                        "relay_read_index": torch.empty((c, k, 2), dtype=torch.int32, device=hidden.device),
                        "source_mask": torch.empty((b,), dtype=torch.int32, device=hidden.device),
                        "source_weights": torch.empty((b, k), dtype=torch.float32, device=hidden.device),
                        "comm_args": runtime.low_latency_comm_args,
                        "tiling": self._upload_low_latency(
                            native.low_latency_dispatch_tiling(
                                runtime.world_size, b, h, k, num_experts, dtype, capacity
                            ),
                            hidden.device,
                        ),
                    }
                    retained += tuple(value for value in tensors.values() if value is not None)
                    runtime.notify_inflight = retained
                    for value in retained:
                        value.record_stream(runtime.stream)
                    record_native(
                        "low_latency_dispatch",
                        native.dispatch_low_latency,
                        runtime.native,
                        tensors,
                        b,
                        h,
                        k,
                        num_experts,
                        output_rows,
                        dtype,
                        runtime.stream.npu_stream,
                    )
                    result = EPHandle(
                        True,
                        num_experts,
                        1,
                        capacity,
                        0,
                        topk_idx,
                        runtime.world_size * capacity if rows is None else None,
                        output_rows if rows is None else rows,
                        [] if rows is None else None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                    result.is_low_latency = True
                    result._routing_versions = {"topk_idx": _routing_state(topk_idx)}
                    result.token_type = tensors["token_type"]
                    result.destination_index = tensors["destination_index"]
                    result.relay_read_index = tensors["relay_read_index"]
                    result.source_mask = tensors["source_mask"]
                    result.source_weights = tensors["source_weights"]
                    result.send_counts = tensors["send_counts"]
                    # Expert counts remain kernel scratch; handle count tensors stay None.
                    result.metadata_only = False
                    result._buffer_token = self._handle_token
                    result.rank, result.world_size = runtime.rank, runtime.world_size
                    result.num_tokens, result.num_topk, result.hidden = b, k, h
                    out, out_scales = tensors["output"], tensors["output_scales"]
                    if rows is not None:
                        out = out.narrow(0, 0, rows)
                        if out_scales is not None:
                            out_scales = out_scales.narrow(0, 0, rows)
                    event = EventOverlap._from_resources(EventHandle(), retained)
                except Exception:
                    runtime.notify_failed = True
                    raise
            event.current_stream_wait(release_handle=True)
            runtime.notify_inflight = None
            return (out, out_scales) if scales is not None else out, None, None, result, event

    def _combine_low_latency(
        self,
        x,
        handle,
        topk_weights,
        bias,
        num_sms,
        num_qps,
        previous_event,
        async_with_compute_stream,
        allocate_on_comm_stream,
    ):
        import torch

        runtime = runtime_of(self)
        runtime.ensure_alive()
        if handle._buffer_token is not self._handle_token or handle.metadata_only:
            raise ValueError("LL handle must come from this buffer's payload dispatch")
        handle._validate_routing()
        if topk_weights is not None or bias is not None:
            raise NotImplementedError("LL combine takes its weights from the handle and does not support bias")
        if (
            type(num_sms) is not int
            or num_sms != 0
            or type(num_qps) is not int
            or num_qps != 0
            or previous_event is not None
            or async_with_compute_stream is not False
            or allocate_on_comm_stream is not False
        ):
            raise NotImplementedError("LL combine supports default scheduling and stream options only")
        if (
            not isinstance(x, torch.Tensor)
            or x.dtype not in (torch.bfloat16, torch.float16)
            or tuple(x.shape) != (handle.num_expanded_tokens, handle.hidden)
            or not x.is_contiguous()
        ):
            raise ValueError("LL combine requires contiguous BF16/FP16 expert output matching its handle")
        native, npu = require_native("EPBuffer.combine"), npu_api()
        b, k, h, e = handle.num_tokens, handle.num_topk, handle.hidden, handle.num_experts
        dtype = str(x.dtype).removeprefix("torch.")
        tiling = native.low_latency_combine_tiling(
            runtime.world_size, b, h, k, e, dtype, handle.num_max_tokens_per_rank
        )
        with runtime.notify_lock:
            if runtime.notify_failed:
                raise RuntimeError("A previous communication launch failed; restart the distributed job")
            producer = EventHandle()
            with npu.stream(runtime.stream):
                producer.current_stream_wait()
                # The LL kernel reads selected valid rows, each with exactly 2H
                # bytes. Expert storage need not cover logical capacity C_B.
                tensors = {
                    "input": x,
                    "output": torch.empty((b, h), dtype=x.dtype, device=x.device),
                    "destination_index": handle.destination_index,
                    "send_counts": handle.send_counts,
                    "source_weights": handle.source_weights,
                    "token_type": handle.token_type,
                    "relay_read_index": handle.relay_read_index,
                    "source_mask": handle.source_mask,
                    "comm_args": runtime.low_latency_comm_args,
                    "tiling": self._upload_low_latency(tiling, x.device),
                }
                retained = tuple(tensors.values())
                for value in retained:
                    if not isinstance(value, torch.Tensor):
                        raise ValueError("LL handle is missing a required tensor")
                    value.record_stream(runtime.stream)
                runtime.notify_inflight = retained
                try:
                    record_native(
                        "low_latency_combine",
                        native.combine_low_latency,
                        runtime.native,
                        tensors,
                        b,
                        h,
                        k,
                        e,
                        dtype,
                        runtime.stream.npu_stream,
                    )
                    event = EventOverlap._from_resources(EventHandle(), retained)
                except Exception:
                    runtime.notify_failed = True
                    raise
            event.current_stream_wait(release_handle=True)
            runtime.notify_inflight = None
            return tensors["output"], None, event

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: Optional[int] = None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        handle: Optional[EPHandle] = None,
        do_handle_copy: bool = False,
        do_cpu_sync: Optional[bool] = None,
        do_expand: Optional[bool] = None,
        do_zero_padding: bool = False,
        use_tma_aligned_col_major_sf: bool = False,
        defer_epilogue: bool = False,
    ) -> Tuple[
        Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        EPHandle,
        EventOverlap,
    ]:
        """Return (expanded_x, None, expanded_weights, handle, event).

        Mesh+Clos uses the expanded layout by default. Explicit do_expand=False is unsupported.
        V2.6 borrows topk_idx. Keep it unchanged for the lifetime of the handle,
        including inference tensors whose in-place updates cannot be detected.
        HT supports H <= 7168, BF16 (H divisible by 16) or FP8 E4M3FN (H divisible by 128)
        with FP32 [T,H/128] scales.
        Fresh calls with resolved num_max_tokens_per_rank <= 256 prefer LL;
        unsupported LL options use HT only before payload launch. HT supports
        fresh/cached expanded routing with expert_alignment=1, num_qps=0/2,
        and num_sms hints 0/32 for BF16 or 0/64 for FP8. These hints
        do not change the fixed 64-block HT launch. JIT preparation rejects
        devices with fewer than 64 available AIVs before Notify.
        HT does not insert collective entry/exit barrier kernels. For HT with
        async_with_compute_stream=True, wait on the returned event on the consuming
        stream before reading the outputs. Otherwise, both HT and LL enqueue the
        wait on the current stream and release the event before returning. Do not
        wait on it again. Ranks must invoke calls in the same order. Fresh control
        storage requires collective initialization before use.
        Fresh HT dispatch requires do_cpu_sync=None/True to read receive counts.
        Cached HT dispatch also accepts False and reuses the handle's counts.
        With an EP group, first JIT use checks readiness before Notify (fresh only)
        and before payload launch. Cross-host route checks apply to both builds.
        Control-layout changes may still require host synchronization.
        LL returns no expanded weights: its combine applies the saved weights
        internally, so expert output must not be preweighted. On a fixed-address
        SDK, JIT builds prepare the device entry on first LL use. Both builds
        check cross-host address tables before payload launch. With CPU sync
        and an existing EP group LL returns exact R rows; otherwise it returns
        P*M*min(K,E/P) capacity rows. Default M resolution is unchanged.
        """
        native = require_native("EPBuffer.dispatch")
        import torch

        runtime = runtime_of(self)
        runtime.ensure_alive()
        npu = npu_api()
        if getattr(runtime, "combine_only", False):
            raise ValueError("Dispatch requires combine_only=False when constructing EPBuffer")
        fresh = handle is None
        if fresh:
            hidden = x[0] if isinstance(x, tuple) and len(x) == 2 else x
            if isinstance(hidden, torch.Tensor) and hidden.ndim == 2:
                capacity = (
                    (self.num_max_tokens_per_rank or hidden.shape[0])
                    if num_max_tokens_per_rank is None
                    else num_max_tokens_per_rank
                )
                within_bound = type(capacity) is int and (
                    not self.num_max_tokens_per_rank or capacity <= self.num_max_tokens_per_rank
                )
                ll_options = (
                    within_bound
                    and do_handle_copy is False
                    and (do_cpu_sync is None or type(do_cpu_sync) is bool)
                    and (do_expand is None or do_expand is True)
                    and defer_epilogue is False
                    and (expert_alignment is None or type(expert_alignment) is int and expert_alignment == 1)
                    and type(num_sms) is int
                    and num_sms == 0
                    and type(num_qps) is int
                    and num_qps == 0
                    and cumulative_local_expert_recv_stats is None
                    and previous_event is None
                    and async_with_compute_stream is False
                    and allocate_on_comm_stream is False
                    and do_zero_padding is False
                    and use_tma_aligned_col_major_sf is False
                )
                plan = self._low_latency_plan(x, topk_idx, topk_weights, num_experts, capacity) if ll_options else None
                if plan is not None:
                    if runtime.capacity != _LL_WORKSPACE_BYTES:
                        raise ValueError(
                            "LL dispatch requires EPBuffer(num_bytes=8589934592), exactly 8 GiB; "
                            f"got {runtime.capacity} bytes for EP{runtime.world_size}"
                        )
                    return self._dispatch_low_latency(
                        x, topk_idx, topk_weights, num_experts, capacity, do_cpu_sync, plan
                    )
        with runtime.notify_lock:
            _check_ht_routes(runtime)
            try:
                # First use is per Runtime, independent of a rank's local compiler cache.
                prepared = runtime.ht_dispatch_program
                first_ht = prepared is None and dispatch_jit_enabled(native)
                if issubclass(type(handle), EPHandle) and handle.is_low_latency:
                    raise NotImplementedError("Cached dispatch is not supported for LL handles")
                if runtime.notify_failed:
                    raise RuntimeError("A previous communication launch failed; restart the distributed job")
                for name, value in (
                    ("async_with_compute_stream", async_with_compute_stream),
                    ("allocate_on_comm_stream", allocate_on_comm_stream),
                    ("do_handle_copy", do_handle_copy),
                    ("do_zero_padding", do_zero_padding),
                    ("use_tma_aligned_col_major_sf", use_tma_aligned_col_major_sf),
                ):
                    if type(value) is not bool:
                        raise TypeError(f"{name} must be bool")
                if do_handle_copy:
                    raise ValueError("do_handle_copy must be False for V2.6 dispatch")
                if defer_epilogue is not False:
                    raise NotImplementedError("EPBuffer.dispatch does not support defer_epilogue")
                if do_expand is not None and do_expand is not True:
                    raise NotImplementedError("Dispatch supports only the expanded expert layout")
                if do_cpu_sync is not None and type(do_cpu_sync) is not bool:
                    raise TypeError("do_cpu_sync must be bool or None")
                if handle is None and do_cpu_sync is False:
                    raise NotImplementedError("Fresh notify requires do_cpu_sync=None/True")
                if expert_alignment is not None and (type(expert_alignment) is not int or expert_alignment != 1):
                    raise NotImplementedError("Dispatch supports expert_alignment=1")
                if (
                    cumulative_local_expert_recv_stats is not None
                    or allocate_on_comm_stream
                    or do_zero_padding
                    or use_tma_aligned_col_major_sf
                ):
                    raise NotImplementedError("Stats, padding and alternate allocation/scale layouts are unavailable")
                if previous_event is not None and (
                    not isinstance(previous_event, EventHandle) or previous_event._device != runtime.device
                ):
                    raise ValueError("previous_event must belong to the buffer NPU")
                fp8 = isinstance(x, tuple)
                if fp8 and len(x) != 2:
                    raise ValueError("FP8 input must be (hidden, scales)")
                hidden, scales = x if fp8 else (x, None)

                def check_tensor(value, dtype, shape=None):
                    return (
                        isinstance(value, torch.Tensor)
                        and value.dtype == dtype
                        and value.device.type == "npu"
                        and value.device.index == runtime.device
                        and value.is_contiguous()
                        and not value.requires_grad
                        and (shape is None or tuple(value.shape) == tuple(shape))
                    )

                if not check_tensor(hidden, torch.float8_e4m3fn if fp8 else torch.bfloat16) or hidden.ndim != 2:
                    raise ValueError(
                        "x must be contiguous BF16, or (FP8 E4M3FN, FP32 scales), on the buffer NPU without grad"
                    )
                tokens, width = hidden.shape
                validate_hidden(width, fp8)
                if self.hidden and width != self.hidden:
                    raise ValueError("hidden differs from buffer configuration")
                if fp8 and not check_tensor(scales, torch.float32, (tokens, width // 128)):
                    raise ValueError("FP8 scales must be contiguous FP32 [T,H/128] on the buffer NPU without grad")
                if type(num_sms) is not int or num_sms not in (0, 64 if fp8 else 32):
                    raise ValueError("num_sms must be 0/32 for BF16 or 0/64 for FP8")
                if type(num_qps) is not int or num_qps not in (0, 2):
                    raise ValueError("Primary dispatch uses two QPs per peer; num_qps=0/2")
                if handle is not None:
                    if (
                        not issubclass(type(handle), EPHandle)
                        or handle._buffer_token is not self._handle_token
                        or handle.metadata_only
                        or handle.metadata_version != 7
                    ):
                        raise ValueError("Cached handle must come from this buffer's successful payload dispatch")
                    if topk_idx is not None:
                        raise ValueError("Cached dispatch inherits routing; omit topk_idx")
                    if num_experts is not None and num_experts != handle.num_experts:
                        raise ValueError("num_experts differs from cached routing")
                    handle._validate_routing()
                    num_experts, topk = handle.num_experts, handle.num_topk
                    if tokens != handle.num_tokens:
                        raise ValueError("Cached dispatch requires the original token count")
                    if width != handle.hidden:
                        raise ValueError("Cached dispatch requires the original hidden size")
                else:
                    if not check_tensor(topk_idx, torch.int64) or topk_idx.ndim != 2 or topk_idx.shape[0] != tokens:
                        raise ValueError("topk_idx must be contiguous int64 [T,K] on the buffer NPU")
                    topk = topk_idx.shape[1]
                workspace_layout(runtime.world_size, tokens, topk, num_experts)
                bound = self.num_max_tokens_per_rank
                num_max_tokens_per_rank = (
                    (bound or tokens) if num_max_tokens_per_rank is None else num_max_tokens_per_rank
                )
                integer("num_max_tokens_per_rank", num_max_tokens_per_rank, tokens, 16384)
                if bound and num_max_tokens_per_rank > bound:
                    raise ValueError("Input/capacity exceeds the buffer token bound")
                if self.num_topk and self.num_topk != topk:
                    raise ValueError("topk differs from buffer configuration")
                if topk_weights is not None and not check_tensor(topk_weights, torch.float32, (tokens, topk)):
                    raise ValueError("topk_weights must be contiguous FP32 [T,K] on the buffer NPU without grad")
                if not fresh:  # Fresh routes check the mapping in _notify.
                    native.notify_check_mapping(runtime.native)
                signature = []
                check_dispatch = runtime.group is not None and (first_ht or runtime.debug_collectives)
                if check_dispatch:
                    signature = [
                        tokens,
                        topk,
                        num_experts,
                        width,
                        num_max_tokens_per_rank,
                        int(fp8),
                        int(topk_weights is not None),
                        int(not fresh),
                        runtime.world_size,
                    ]
                if first_ht:
                    from ..._jit import prepare

                    # Check AIV capacity before Notify. The program uses runtime tiling.
                    with npu.stream(runtime.stream):
                        prepared = prepare(native, runtime.world_size)
            except Exception as exc:
                _collective_check(runtime, exc, [], "Dispatch", force=first_ht)
                raise

            # Only a collective Dispatch preflight needs Notify to report errors to peers.
            if fresh:
                _, _, _, handle, _ = self._notify(
                    hidden,
                    topk_idx,
                    topk_weights,
                    None,
                    num_experts,
                    num_max_tokens_per_rank,
                    1,
                    0,
                    0,
                    previous_event,
                    None,
                    True,
                    False,
                    None,
                    do_handle_copy,
                    True,
                    True,
                    False,
                    False,
                    dispatch_signature=signature if check_dispatch else None,
                )
            error, tensors = None, {}
            try:
                rows, local_rows = handle.address_stride, handle.num_expanded_tokens
                layout_key = (runtime.world_size, tokens, topk, num_experts, rows, fp8, topk_weights is not None, width)
                layout = handle._dispatch_layout_cache.get(layout_key)
                if layout is None:
                    layout = dispatch_layout(*layout_key)
                    native_layout = native.dispatch_layout(runtime.rank, *layout_key)
                    if native_layout.get("aggregate_protocol") != layout["aggregate_protocol"] or any(
                        layout[key] != value for key, value in native_layout.items()
                    ):
                        raise RuntimeError("Python/native dispatch layouts differ; rebuild the installed package")
                    handle._dispatch_layout_cache[layout_key] = layout
                if layout["workspace_bytes"] > runtime.capacity // 2:
                    raise ValueError(
                        f"Dispatch needs at least {2 * layout['num_bytes']} SHMEM bytes per rank for the actual receive counts"
                    )
                if previous_event is not None:
                    previous_event.current_stream_wait()
                producer = EventHandle()
                with npu.stream(runtime.stream):
                    producer.current_stream_wait()
                    with torch.inference_mode(False), torch.no_grad():
                        if getattr(handle, "dispatch_dst", None) is None:
                            # Preserve Notify's original stride/sentinel ABI for Combine.
                            raw = handle.dst.to(torch.int64)
                            flat = torch.where(raw == -(1 << 63), 0, torch.where(raw < 0, ~raw, raw))
                            encoded = flat // rows * layout["address_stride"] + flat % rows
                            encoded = torch.where(raw < 0, ~encoded, encoded)
                            handle.dispatch_dst = torch.where(raw == -(1 << 63), raw, encoded)
                    out = _payload_empty((local_rows, width), dtype=hidden.dtype, device=hidden.device)
                    out_weights = (
                        torch.empty((local_rows,), dtype=torch.float32, device=hidden.device)
                        if topk_weights is not None
                        else None
                    )
                    out_scales = (
                        _payload_empty((local_rows, width // 128), dtype=torch.float32, device=hidden.device)
                        if fp8
                        else None
                    )
                    peer_plan = getattr(handle, "_peer_plan", None)
                    if runtime.native.peer_table and peer_plan is None:
                        raise ValueError("Dispatch requires the peer table generated by Notify; recreate the handle")
                    tensors = dict(
                        plan=peer_plan,
                        dedup_group_size=1 if getattr(handle, "_rank_return_plan", False) else 8,
                        input=hidden,
                        output=out,
                        dst=handle.dispatch_dst,
                        forward_list=handle.forward_list,
                        forward_counts=handle.forward_counts,
                        weights=topk_weights,
                        output_weights=out_weights,
                        scales=scales,
                        output_scales=out_scales,
                    )
                    if prepared is not None:
                        tensors["jit_prepared"] = prepared
                    # Private benchmark hook; ordinary API calls do not allocate
                    # profile buffers or create device timing events.
                    diagnostics = getattr(self, "_dispatch_diagnostics", None)
                    launch_flags = 0
                    if diagnostics is not None:
                        tensors["benchmark_barriers"] = diagnostics.get("benchmark_barriers", False)
                        tensors["benchmark_entry_barrier"] = diagnostics.get("benchmark_entry_barrier", False)
                        tensors["profile"] = diagnostics.get("profile")
                        tensors["weight_profile"] = diagnostics.get("weight_profile")
                        tensors["rotation_wqes"] = diagnostics.get("rotation_wqes", 4)
                        tensors["detail_profile"] = diagnostics.get("detail_profile")
                        tensors["detail_mode"] = diagnostics.get("detail_mode", 0)
                        # Match native dispatch: an exit barrier also implies an entry barrier.
                        exit_barrier = bool(tensors["benchmark_barriers"])
                        entry_barrier = exit_barrier or bool(tensors["benchmark_entry_barrier"])
                        launch_flags = int(tensors["profile"] is not None) | (entry_barrier << 1) | (exit_barrier << 2)
                    if signature:
                        signature += [
                            rows,
                            int(runtime.native.peer_table),
                            int(peer_plan is not None),
                            launch_flags,
                            tensors["dedup_group_size"],
                        ]
                    retained = tuple(value for value in tensors.values() if torch.is_tensor(value)) + (
                        handle.topk_idx,
                        *(getattr(handle, name) for name in _PERSISTENT),
                    )
                    for tensor in retained:
                        tensor.record_stream(runtime.stream)
                    routing_versions = {
                        name: _routing_state(getattr(handle, name))
                        for name in (
                            "topk_idx",
                            "dispatch_dst",
                            *_PERSISTENT,
                            *(("_peer_plan",) if peer_plan is not None else ()),
                        )
                    }
                    if runtime.debug_collectives and not handle._routing_versions:
                        runtime.stream.synchronize()
            except Exception as exc:
                error = exc
            _collective_check(runtime, error, signature, "Dispatch", phase=int(fresh), force=first_ht)
            if first_ht:
                # Publish only after all ranks have passed preparation, so a retry stays collective.
                runtime.ht_dispatch_program = prepared
            runtime.notify_inflight = retained
            try:
                with npu.stream(runtime.stream):
                    if diagnostics is not None:
                        tensors["kernel_timing"] = diagnostics.get("kernel_timing", True)
                    device_times = record_native(
                        "internode_dispatch",
                        native.dispatch,
                        runtime.native,
                        tensors,
                        tokens,
                        topk,
                        num_experts,
                        rows,
                        local_rows,
                        fp8,
                        runtime.stream.npu_stream,
                    )
                    if diagnostics is not None:
                        diagnostics["device_ms"] = device_times
                        diagnostics["device_phase_names"] = ("entry_barrier", "kernel", "exit_barrier", "device_total")
                    handle.metadata_only = False
                    handle.num_sms = 64 if fp8 else 32
                    handle._routing_versions = routing_versions
                    event = EventOverlap._from_resources(EventHandle(), retained)
                if not async_with_compute_stream:
                    event.current_stream_wait(release_handle=True)
                runtime.notify_inflight = None
                return (out, out_scales) if fp8 else out, None, out_weights, handle, event
            except Exception:
                runtime.notify_failed = True
                raise

    def combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event: EventHandle = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        defer_epilogue: bool = False,
        use_fp32_output: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """Combine expert rows using the backend recorded by the dispatch handle.

        LL applies handle.source_weights internally to unweighted BF16/FP16
        expert results. HT sums BF16 expert results without implicit weighting.
        HT can also return per-route weights. LL returns None for the weights.
        Both keep the handle reusable. Combine uses the backend saved by dispatch.
        """
        native = require_native("EPBuffer.combine")
        import torch

        if issubclass(type(handle), EPHandle) and handle.is_low_latency:
            if defer_epilogue is not False:
                raise NotImplementedError("EPBuffer.combine does not support defer_epilogue")
            if use_fp32_output is not False:
                raise NotImplementedError("EPBuffer.combine does not support use_fp32_output")
            return self._combine_low_latency(
                x,
                handle,
                topk_weights,
                bias,
                num_sms,
                num_qps,
                previous_event,
                async_with_compute_stream,
                allocate_on_comm_stream,
            )
        runtime = runtime_of(self)
        runtime.ensure_alive()
        npu = npu_api()
        with runtime.notify_lock:
            error, signature, retained = None, [], ()
            try:
                if defer_epilogue is not False:
                    raise NotImplementedError("EPBuffer.combine does not support defer_epilogue")
                if use_fp32_output is not False:
                    raise NotImplementedError("EPBuffer.combine does not support use_fp32_output")
                if runtime.notify_failed:
                    raise RuntimeError("A previous communication launch failed; restart the distributed job")
                if type(async_with_compute_stream) is not bool or type(allocate_on_comm_stream) is not bool:
                    raise TypeError("Stream options must be bool")
                if bias is not None:
                    raise NotImplementedError("Combine currently supports bias=None")
                if allocate_on_comm_stream:
                    raise NotImplementedError("Mesh+Clos requires allocate_on_comm_stream=False")
                if type(num_sms) is not int or num_sms not in (0, 64):
                    raise ValueError("Combine uses 64 AIVs; num_sms=0/64")
                if type(num_qps) is not int or num_qps not in (0, 2):
                    raise ValueError("Combine uses two QPs per cross sender; num_qps=0/2")
                if previous_event is not None and (
                    not isinstance(previous_event, EventHandle) or previous_event._device != runtime.device
                ):
                    raise ValueError("previous_event must belong to the buffer NPU")
                if (
                    not issubclass(type(handle), EPHandle)
                    or handle._buffer_token is not self._handle_token
                    or handle.metadata_only
                    or handle.metadata_version != 7
                ):
                    raise ValueError("Combine needs this buffer's successful expanded payload dispatch handle")
                if not handle.do_expand or handle.expert_alignment != 1:
                    raise ValueError("Combine supports expanded layout without padding")
                if handle.rank != runtime.rank or handle.world_size != runtime.world_size:
                    raise ValueError("Handle topology differs from the buffer")
                handle._validate_routing()
                local_rows = handle.num_expanded_tokens
                if (
                    not isinstance(x, torch.Tensor)
                    or x.dtype != torch.bfloat16
                    or x.device.type != "npu"
                    or x.device.index != runtime.device
                    or not x.is_contiguous()
                    or x.requires_grad
                    or tuple(x.shape) != (local_rows, handle.hidden)
                ):
                    raise ValueError(
                        "x must be contiguous BF16 [num_expanded_tokens,H] matching the handle on the buffer NPU without grad"
                    )
                tokens, topk, chunk = handle.num_tokens, handle.num_topk, handle.chunk_tokens
                diagnostics = getattr(self, "_combine_diagnostics", None)
                profile, profile_sample, chunk_profile, peer_profile = None, 0, None, None
                if diagnostics is not None:
                    profile, profile_sample = diagnostics["profile"], diagnostics["sample"]
                    chunk_profile = diagnostics["chunks"]
                    peer_profile = diagnostics["peers"]
                    if getattr(native, "combine_peer_profile_version", lambda: 0)() != 1:
                        raise RuntimeError("Rebuild/install all ranks for Combine peer profile v1")
                    if getattr(native, "combine_chunk_profile_version", lambda: 0)() != 2:
                        raise RuntimeError("Rebuild/install all ranks for Combine chunk profile v2")
                    chunks = (tokens + chunk - 1) // chunk + min(4, tokens, chunk) - 1
                    groups = runtime.world_size // min(runtime.world_size, 64)
                    if (
                        not isinstance(peer_profile, torch.Tensor)
                        or peer_profile.dtype != torch.int64
                        or peer_profile.device != x.device
                        or tuple(peer_profile.shape) != (2, runtime.world_size, chunks, 2, 16)
                        or not peer_profile.is_contiguous()
                        or peer_profile.requires_grad
                    ):
                        raise ValueError("Invalid Combine peer profile tensor shape/dtype/device")
                    if (
                        not isinstance(chunk_profile, torch.Tensor)
                        or chunk_profile.dtype != torch.int64
                        or chunk_profile.device != x.device
                        or tuple(chunk_profile.shape) != (64, (groups + 2) * chunks, 36)
                        or not chunk_profile.is_contiguous()
                        or chunk_profile.requires_grad
                    ):
                        raise ValueError("Invalid Combine chunk profile tensor shape/dtype/device")
                    integer("Combine profile sample", profile_sample, 1, (1 << 63) - 1)
                    if getattr(native, "combine_profile_version", lambda: 0)() != 4:
                        raise RuntimeError("Rebuild/install all ranks for Combine profile v4")
                    if (
                        not isinstance(profile, torch.Tensor)
                        or profile.dtype != torch.int64
                        or profile.device != x.device
                        or tuple(profile.shape) != (64, 72)
                        or not profile.is_contiguous()
                        or profile.requires_grad
                    ):
                        raise ValueError("Combine profile must be contiguous int64 [64,72] on the buffer NPU")
                if topk_weights is not None and (
                    not isinstance(topk_weights, torch.Tensor)
                    or topk_weights.dtype != torch.float32
                    or topk_weights.device != x.device
                    or tuple(topk_weights.shape) != (local_rows,)
                    or not topk_weights.is_contiguous()
                    or topk_weights.requires_grad
                ):
                    raise ValueError(
                        "topk_weights must be contiguous FP32 [num_expanded_tokens] on the buffer NPU without grad"
                    )
                rows, gathered = handle.address_stride, handle._gather_stride
                ep8_pipeline = runtime.world_size == 8 and getattr(handle, "_rank_return_plan", False)
                if ep8_pipeline:
                    required_version = 2 if topk_weights is not None else 1
                    if (
                        getattr(native, "combine_ep8_version", getattr(native, "combine_ep8_mte_version", lambda: 0))()
                        < required_version
                    ):
                        raise RuntimeError(f"Rebuild/install all ranks for EP8 return pipeline v{required_version}")
                layout_key = (runtime.world_size, tokens, topk, rows, gathered, chunk, handle.hidden)
                cached = handle._combine_layout_cache
                if cached is None or cached[0] != layout_key:
                    layout = combine_layout(*layout_key)
                    expected = native.combine_layout(runtime.rank, *layout_key)
                    if dict(expected) != layout:
                        raise RuntimeError("Python/native combine layouts differ; rebuild the installed package")
                    handle._combine_layout_cache = (layout_key, layout)
                else:
                    layout = cached[1]
                reuse_tokens = 0
                forced_reuse = getattr(self, "_combine_reuse_tokens", 0)
                combine_capacity = getattr(self, "_combine_capacity_limit", runtime.capacity // 2)
                integer("Combine capacity", combine_capacity, 1, runtime.capacity // 2)
                if forced_reuse or layout["workspace_bytes"] > combine_capacity:
                    from ...buffers._combine_reuse import select_window

                    if getattr(handle, "_rank_return_plan", False):
                        raise ValueError("Combine workspace reuse requires a server-deduplicated handle")
                    if getattr(native, "combine_reuse_version", lambda: 0)() != 1:
                        raise RuntimeError("Rebuild/install all ranks for Combine workspace reuse")
                    reuse_tokens, layout = select_window(layout_key, combine_capacity, forced_reuse)
                    if profile is not None or getattr(self, "_combine_stage_input", False):
                        raise ValueError("Combine reuse cannot use staging or legacy diagnostics")
                stage_input = bool(getattr(self, "_combine_stage_input", False))
                if stage_input:
                    if getattr(native, "combine_input_staging_version", lambda: 0)() != 1:
                        raise RuntimeError("Rebuild/install all ranks for Combine input staging")
                    staging_end = (layout["workspace_bytes"] + 511) // 512 * 512 + rows * handle.hidden * 2
                    if staging_end > runtime.capacity // 2:
                        raise ValueError("Combine input staging exceeds its reserved SHMEM half")
                if previous_event is not None:
                    previous_event.current_stream_wait()
                producer = EventHandle()
                with npu.stream(runtime.stream):
                    producer.current_stream_wait()
                    output = torch.empty((tokens, handle.hidden), dtype=torch.bfloat16, device=x.device)
                    tensors = {
                        name: getattr(handle, name)
                        for name in (
                            "forward_list",
                            "forward_counts",
                            "backward_list",
                            "backward_counts",
                            "server_mask",
                            "chunk_ranges",
                            "chunk_masks",
                        )
                    }
                    tensors.update(input=x, output=output)
                    if reuse_tokens:
                        from ...buffers._combine_reuse import build_plan

                        reuse_backward, reuse_offsets = build_plan(handle, reuse_tokens)
                        tensors.update(
                            reuse_tokens=reuse_tokens, reuse_backward=reuse_backward, reuse_offsets=reuse_offsets
                        )
                    if stage_input:
                        tensors["stage_input"] = True
                    if ep8_pipeline:
                        tensors["ep8_rank_pipeline"] = True
                    output_weights = None
                    if topk_weights is not None:
                        output_weights = torch.empty((tokens, topk), dtype=torch.float32, device=x.device)
                        tensors.update(
                            weights=topk_weights,
                            weight_output=output_weights,
                            weight_return_meta=handle.weight_return_meta,
                        )
                    retained = (x, output, handle.topk_idx, *(getattr(handle, name) for name in _PERSISTENT))
                    if reuse_tokens:
                        retained += (reuse_backward, reuse_offsets)
                    if profile is not None:
                        tensors.update(
                            profile=profile,
                            profile_sample=profile_sample,
                            chunk_profile=chunk_profile,
                            peer_profile=peer_profile,
                        )
                        retained += (profile, chunk_profile, peer_profile)
                    if output_weights is not None:
                        retained += (topk_weights, output_weights)
                    for tensor in retained:
                        tensor.record_stream(runtime.stream)
                signature = [
                    tokens,
                    topk,
                    chunk,
                    rows,
                    gathered,
                    runtime.capacity,
                    int(topk_weights is not None),
                    handle.hidden,
                ]
                signature += [int(profile is not None), profile_sample]
                signature += [int(ep8_pipeline)]
                signature += [int(stage_input)]
                signature += [reuse_tokens, combine_capacity]
            except Exception as exc:
                error = exc
            _collective_check(runtime, error, signature, "Combine")
            self._combine_last_reuse_tokens = reuse_tokens
            runtime.notify_inflight = retained
            try:
                with npu.stream(runtime.stream):
                    record_native(
                        "internode_combine",
                        native.combine,
                        runtime.native,
                        tensors,
                        tokens,
                        topk,
                        rows,
                        gathered,
                        local_rows,
                        chunk,
                        runtime.stream.npu_stream,
                    )
                    event = EventOverlap._from_resources(EventHandle(), retained)
                if not async_with_compute_stream:
                    event.current_stream_wait(release_handle=True)
                runtime.notify_inflight = None
                return output, output_weights, event
            except Exception:
                runtime.notify_failed = True
                raise

    def _notify(
        self,
        x,
        topk_idx,
        topk_weights,
        stats,
        num_experts,
        capacity,
        alignment,
        cores,
        qps,
        previous_event,
        previous_epilogue,
        async_with_compute,
        allocate_on_comm,
        handle,
        copy_handle,
        cpu_sync,
        expand,
        zero_padding,
        aligned_sf,
        chunk_tokens=256,
        rank_dedup=None,
        dispatch_signature=None,
    ):
        import torch

        runtime = runtime_of(self)
        runtime.ensure_alive()
        native = require_native("EPBuffer.dispatch")
        npu = npu_api()
        with runtime.notify_lock:
            signature = []
            error = None
            try:
                if runtime.notify_failed:
                    raise RuntimeError("A previous notify launch failed; recreate the distributed job")
                if rank_dedup is None:
                    rank_dedup = getattr(self, "_notify_rank_dedup", runtime.world_size in (8, 16))
                if type(rank_dedup) is not bool:
                    raise TypeError("rank_dedup must be bool")
                if rank_dedup and not runtime.combine_only and runtime.world_size not in (8, 16):
                    raise ValueError("Rank-deduplicated Dispatch supports EP8/16")
                for name, value in (
                    ("async_with_compute_stream", async_with_compute),
                    ("allocate_on_comm_stream", allocate_on_comm),
                    ("do_handle_copy", copy_handle),
                    ("do_zero_padding", zero_padding),
                    ("use_tma_aligned_col_major_sf", aligned_sf),
                ):
                    if type(value) is not bool:
                        raise TypeError(f"{name} must be bool")
                if expand is not True:
                    raise NotImplementedError("Full notify requires explicit do_expand=True")
                if handle is not None:
                    raise NotImplementedError("Only fresh notify is implemented; pass handle=None")
                if cpu_sync is not None and cpu_sync is not True:
                    raise NotImplementedError("Fresh notify requires do_cpu_sync=None/True")
                if alignment is not None and (type(alignment) is not int or alignment != 1):
                    raise NotImplementedError("Notify supports expert_alignment=1")
                if type(cores) is not int or cores not in (0, 32, 64) or type(qps) is not int or qps != 0:
                    raise ValueError("Notify supports 32/64 AIVs and MTE; num_sms=0/32/64, num_qps=0")
                notify_cores = cores or 64
                if allocate_on_comm or zero_padding or aligned_sf or stats is not None or previous_epilogue is not None:
                    raise NotImplementedError(
                        "Padding, stats, epilogue events and allocation options are not implemented"
                    )
                if previous_event is not None and not isinstance(previous_event, EventHandle):
                    raise TypeError("previous_event must be an EventHandle")
                if previous_event is not None and previous_event._device != runtime.device:
                    raise ValueError("previous_event belongs to another device")
                if (
                    not isinstance(x, torch.Tensor)
                    or x.ndim != 2
                    or x.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
                    or x.device.type != "npu"
                    or x.device.index != runtime.device
                    or not x.is_contiguous()
                    or x.requires_grad
                ):
                    raise ValueError("x must be a contiguous BF16/FP8 [T,H] NPU tensor without grad")
                tokens, hidden = x.shape
                validate_hidden(hidden, x.dtype == torch.float8_e4m3fn)
                if self.hidden and hidden != self.hidden:
                    raise ValueError("hidden differs from buffer configuration")
                if (
                    not isinstance(topk_idx, torch.Tensor)
                    or topk_idx.ndim != 2
                    or topk_idx.dtype != torch.int64
                    or topk_idx.device != x.device
                    or topk_idx.shape[0] != tokens
                    or not topk_idx.is_contiguous()
                ):
                    raise ValueError("topk_idx must be contiguous int64 [T,K] on the buffer NPU")
                if copy_handle:
                    raise ValueError("do_handle_copy must be False for V2.6 dispatch")
                topk = topk_idx.shape[1]
                layout = workspace_layout(runtime.world_size, tokens, topk, num_experts, chunk_tokens)
                if topk_weights is not None and (
                    not isinstance(topk_weights, torch.Tensor)
                    or topk_weights.dtype != torch.float32
                    or topk_weights.device != x.device
                    or topk_weights.shape != topk_idx.shape
                    or not topk_weights.is_contiguous()
                    or topk_weights.requires_grad
                ):
                    raise ValueError("topk_weights must be contiguous FP32 [T,K] without grad")
                bound = self.num_max_tokens_per_rank
                capacity = (bound or tokens) if capacity is None else capacity
                integer("num_max_tokens_per_rank", capacity, tokens, 16384)
                if bound and (tokens > bound or capacity > bound):
                    raise ValueError("Input/capacity exceeds the buffer token bound")
                if self.num_topk and self.num_topk != topk:
                    raise ValueError("topk differs from buffer configuration")
                if layout["workspace_bytes"] > runtime.capacity // 2:
                    raise ValueError(
                        f"Notify requires at least {2 * layout['num_bytes']} SHMEM bytes per rank (reserved halves)"
                    )
                specification = native.notify_layout(
                    runtime.rank,
                    runtime.world_size,
                    tokens,
                    topk,
                    num_experts,
                    chunk_tokens,
                    combine_only=runtime.combine_only,
                    num_cores=notify_cores,
                )
                if specification["workspace_bytes"] != layout["workspace_bytes"]:
                    raise RuntimeError("Python/native notify layouts differ; rebuild the installed package")
                native.notify_check_mapping(runtime.native)
                signature = [tokens, topk, num_experts, hidden, capacity, chunk_tokens, notify_cores, int(rank_dedup)]
            except Exception as exc:
                error = exc
            if dispatch_signature is None:
                _collective_check(runtime, error, signature, "Notify")
            elif error is not None:
                _collective_check(runtime, error, [], "Dispatch", force=True)

            # Keep the borrowed indices alive while Notify builds routing metadata.
            tensors = {}
            error = None
            try:
                if previous_event is not None:
                    previous_event.current_stream_wait()
                producer = EventHandle()
                with npu.stream(runtime.stream):
                    producer.current_stream_wait()
                    # Internal metadata keeps version counters even inside inference_mode.
                    with torch.inference_mode(False), torch.no_grad():
                        tensors = {
                            name: torch.empty(shape, dtype=getattr(torch, dtype), device=x.device)
                            for name, (shape, dtype) in specification["tensors"].items()
                        }
                    topk_idx.record_stream(runtime.stream)
                    for tensor in tensors.values():
                        tensor.record_stream(runtime.stream)
                    if runtime.debug_collectives:
                        runtime.stream.synchronize()
            except Exception as exc:
                error = exc
            if dispatch_signature is None:
                _collective_check(runtime, error, signature, "Notify", phase=1)
            else:
                _collective_check(runtime, error, dispatch_signature + [int(rank_dedup)], "Dispatch", force=True)
            runtime.notify_inflight = (topk_idx, tensors)
            try:
                with npu.stream(runtime.stream):
                    routing_diagnostics = getattr(self, "_routing_diagnostics", None)
                    if routing_diagnostics is not None:
                        tensors["kernel_timing"] = True
                    notify_ms, prepare_ms = native.notify(
                        runtime.native,
                        topk_idx,
                        tensors,
                        tokens,
                        topk,
                        num_experts,
                        runtime.stream.npu_stream,
                        chunk_tokens,
                        num_cores=notify_cores,
                        rank_dedup=rank_dedup,
                    )
                    if routing_diagnostics is not None:
                        routing_diagnostics["notify_device_ms"] = notify_ms
                        routing_diagnostics["prepare_device_ms"] = prepare_ms
                        routing_diagnostics["plan_in_notify"] = not runtime.combine_only
                        routing_diagnostics["plan_in_notify_kernel"] = True
                    tensors.pop("kernel_timing", None)
                    local_experts = num_experts // runtime.world_size
                    begin = runtime.rank * local_experts
                    with torch.inference_mode(False), torch.no_grad():
                        counts = tensors["expert_totals"][begin : begin + local_experts].clone()
                        prefix = counts.cumsum(0, dtype=torch.int32)
                        summary = torch.cat((counts, tensors["rank_rows"], tensors["gather_rows"])).cpu().tolist()
                    count_list = summary[:local_experts]
                    rows = summary[local_experts : local_experts + runtime.world_size]
                    gathered = summary[local_experts + runtime.world_size :]
                    # Keep the allocation alive through this contiguous view.
                    # Padding is unwritten; only actual expanded rows are valid.
                    with torch.inference_mode(False), torch.no_grad():
                        tensors["weight_return_meta"] = tensors["weight_return_meta"][: rows[runtime.rank]]
                    # num_recv_tokens (deduplicated layout) is unavailable; expanded count is exact.
                    result = EPHandle(
                        True,
                        num_experts,
                        1,
                        capacity,
                        notify_cores,
                        topk_idx,
                        None,
                        rows[runtime.rank],
                        count_list,
                        None,
                        prefix,
                        counts,
                        None,
                        None,
                        None,
                        None,
                    )
                    for name in _PERSISTENT:
                        setattr(result, name, tensors[name])
                    if "_peer_plan" in tensors:
                        result._peer_plan = tensors["_peer_plan"]
                    result.address_stride = max(1, max(rows))
                    result._gather_stride = max(1, max(gathered))
                    result.rank, result.world_size = runtime.rank, runtime.world_size
                    result.num_tokens, result.num_topk = tokens, topk
                    result.hidden = hidden
                    result.chunk_tokens = chunk_tokens
                    result._rank_return_plan = rank_dedup
                    result._buffer_token = self._handle_token
                    result.trace = None
                    retained = (
                        topk_idx,
                        counts,
                        prefix,
                        *(tensors[name] for name in _PERSISTENT),
                        *((tensors["_peer_plan"],) if "_peer_plan" in tensors else ()),
                    )
                    event = EventOverlap._from_resources(EventHandle(), retained)
                if not async_with_compute:
                    event.current_stream_wait(release_handle=True)
                runtime.notify_inflight = None
                return None, None, None, result, event
            except Exception as exc:
                runtime.notify_failed = True
                # Retain allocations until destroy. Peers may already be waiting to launch the payload.
                if dispatch_signature is not None:
                    _collective_check(runtime, exc, [], "Dispatch", phase=1, force=True)
                raise

    def abort_host_wait(self) -> None:
        _unavailable("EPBuffer.abort_host_wait")

    def abort_local(self) -> None:
        _unavailable("EPBuffer.abort_local")

    def reinitialize(self):
        _unavailable("EPBuffer.reinitialize")


# Accept Ascend keywords while preserving the V2.6 signatures.
EPHandle.__init__ = keyword_aliases(EPHandle.__init__, {"num_compute_units": "num_sms"})
EPBuffer.__init__ = keyword_aliases(EPBuffer.__init__, {"num_device_timeout_secs": "num_gpu_timeout_secs"})
EPBuffer.dispatch = keyword_aliases(
    EPBuffer.dispatch,
    {"num_compute_units": "num_sms", "use_aligned_col_major_sf": "use_tma_aligned_col_major_sf"},
)
EPBuffer.combine = keyword_aliases(EPBuffer.combine, {"num_compute_units": "num_sms"})
EPBuffer.get_theoretical_num_sms = keyword_aliases(
    EPBuffer.get_theoretical_num_sms,
    {
        "scaleup_gbs": "nvlink_gbs",
        "scaleout_gbs": "rdma_gbs",
        "compute_unit_read_gbs": "sm_read_gbs",
        "compute_unit_write_gbs": "sm_write_gbs",
        "compute_read_gbs": "sm_read_gbs",
        "compute_write_gbs": "sm_write_gbs",
    },
)
EPBuffer.get_theoretical_num_compute_units = EPBuffer.get_theoretical_num_sms
EPBuffer.get_theoretical_num_qps = keyword_aliases(EPBuffer.get_theoretical_num_qps, {"num_compute_units": "num_sms"})
