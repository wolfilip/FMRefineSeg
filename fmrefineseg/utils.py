"""Training utilities (adapted from MAE: https://github.com/facebookresearch/mae)."""

import math
import os

import torch
import torch.distributed as dist


def adjust_learning_rate(optimizer, epoch, args):
    """Per-iteration lr: linear warmup, then half-cycle cosine decay to ``min_lr``."""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs
    else:
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (
            1.0
            + math.cos(
                math.pi
                * (epoch - args.warmup_epochs)
                / (args.epochs - args.warmup_epochs)
            )
        )
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


class NativeScaler:
    """AMP gradient scaler with optional gradient clipping and accumulation."""

    def __init__(self):
        self._scaler = torch.amp.GradScaler()

    def __call__(
        self, loss, optimizer, clip_grad=None, parameters=None, update_grad=True
    ):
        self._scaler.scale(loss).backward()
        if update_grad:
            if clip_grad is not None:
                self._scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            self._scaler.step(optimizer)
            self._scaler.update()

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def init_distributed_mode(args):
    """Initialise DDP when launched with torchrun, otherwise run on a single GPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ["LOCAL_RANK"])
        args.distributed = True
        torch.cuda.set_device(args.gpu)
        dist.init_process_group(backend="nccl", init_method="env://")
        dist.barrier()
    else:
        args.rank, args.world_size, args.gpu = 0, 1, 0
        args.distributed = False


def is_main_process():
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def all_reduce_mean(x):
    if dist.is_available() and dist.is_initialized():
        t = torch.tensor(x, device="cuda")
        dist.all_reduce(t)
        return (t / dist.get_world_size()).item()
    return x
