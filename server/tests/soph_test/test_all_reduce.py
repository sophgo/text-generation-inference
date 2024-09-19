import time
import torch
import torch.distributed as dist
import logging
import os
# from helper import init_logger, is_master, is_slave, is_rank_table_valid
import torch_tpu
TPU = "tpu"

# get rank and world_size from env
rank = os.environ.get("LOCAL_RANK")
world_size = os.environ.get("LOCAL_WORLD_SIZE")
if rank == None:
    rank = os.environ.get("OMPI_COMM_WORLD_RANK", 0)
    world_size = os.environ.get("OMPI_COMM_WORLD_SIZE", 1)

torch_tpu.tpu.set_device(int(rank))
dist.init_process_group(backend="sccl", rank=int(rank), world_size=int(world_size))
logger = logging.getLogger('sccl_logger')

tensor = torch.ones((6,8192), dtype=torch.float16, device=f'tpu:{rank}')

logger.info(f"before reduce: {tensor.cpu()}")

dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

logger.info(f"after reduce: {tensor.cpu()}")

# torchrun --nproc_per_node 2 --nnodes 1 all_reduce.py
