import torch
from torch import Tensor
import torch.distributed as dist


def fp16_allreduce_hook(state: dict, bucket) -> torch.futures.Future[Tensor]:
    '''DDP communication hook: average the gradients in fp16 instead of fp32, which
    halves the traffic between the GPUs.
    Unlike torch's fp16_compress_hook, every bucket is first scaled such that its largest
    value over all ranks is 2^14 / world_size, so small gradients don't underflow: values
    down to 1e-8 of the largest one keep the full fp16 precision.
    inf & nan are kept, so GradScaler still finds them.'''
    world_size = dist.get_world_size()
    buffer: Tensor = bucket.buffer()
    if isinstance(state.get("stream"), torch.cuda.Stream):
        stream = state["stream"]
    else:
        stream = state["stream"] = torch.cuda.Stream()

    # Run on a separate stream. Otherwise the backward pass would wait at every bucket
    # for all other ranks to reach the same point, because of the first all_reduce.
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        max_ = buffer.abs().max()
        dist.all_reduce(max_, op=dist.ReduceOp.MAX)     # only blocks `stream`
        # max_ == inf -> scale == 0 -> inf * 0 == nan
        scale = (2.0**14 / world_size) / max_.clamp_min(1e-30)
        compressed = (buffer * scale).half()
        future = dist.all_reduce(compressed, async_op=True).get_future()

    def decompress(future) -> Tensor:
        # This runs on another stream than the one `scale` was allocated on. Without
        # record_stream its memory could be reused before div_ has run on the GPU.
        scale.record_stream(torch.cuda.current_stream())
        return buffer.copy_(future.value()[0]).div_(scale * world_size)

    return future.then(decompress)
