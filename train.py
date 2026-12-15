"""Train and evaluate FM + DM + RM on a semantic segmentation dataset."""

import argparse
import datetime
import json
import os
import random
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import (
    DataLoader,
    DistributedSampler,
    RandomSampler,
    SequentialSampler,
)
from torchmetrics import JaccardIndex

from dataset import build_datasets
from fmrefineseg import FMRefineSeg
from fmrefineseg.utils import (
    NativeScaler,
    adjust_learning_rate,
    all_reduce_mean,
    init_distributed_mode,
    is_main_process,
)


def get_args_parser():
    p = argparse.ArgumentParser("FM + DM + RM segmentation", add_help=True)
    p.add_argument(
        "--config", type=str, default=None, help="YAML config; CLI flags override it"
    )

    # data
    p.add_argument("--data_root", type=str, default=None, help="dataset root directory")
    p.add_argument("--dataset_name", type=str, default="dataset")
    p.add_argument("--nb_classes", type=int, default=2)
    p.add_argument("--in_chans", type=int, default=3, help="number of input bands")
    p.add_argument("--input_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=10)

    # model
    p.add_argument("--backbone", type=str, default="dinov3_vitb16")
    p.add_argument("--hub_repo", type=str, default="facebookresearch/dinov3")
    p.add_argument(
        "--hub_source", type=str, default="github", choices=["github", "local"]
    )
    p.add_argument(
        "--fm_weights", type=str, default=None, help="path/URL of the DINOv3 weights"
    )
    p.add_argument(
        "--token_out_dim", type=int, default=4, help="projected FM feature size d_p"
    )

    # optimisation
    p.add_argument("--batch_size", type=int, default=64, help="per GPU")
    p.add_argument("--accum_iter", type=int, default=1)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--clip_grad", type=float, default=None)
    p.add_argument(
        "--loss",
        type=str,
        default="bce_onehot",
        choices=["bce_onehot", "ce_ignore"],
        help="bce_onehot: BCE-with-logits against one-hot masks; "
        "ce_ignore: cross-entropy ignoring label -1",
    )
    p.add_argument(
        "--miou_average", type=str, default="macro", choices=["macro", "micro"]
    )
    p.add_argument(
        "--ignore_index", type=int, default=None, help="ignored label in the mIoU"
    )

    # misc
    p.add_argument("--output_dir", type=str, default="./outputs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--eval", action="store_true", help="only evaluate --checkpoint on the test set"
    )
    p.add_argument("--checkpoint", type=str, default=None)
    return p


def parse_args():
    parser = get_args_parser()
    args = parser.parse_args()
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        for key, value in config.items():
            if not hasattr(args, key):
                raise ValueError(f"unknown config key {key!r} in {args.config}")
            # values given on the command line take precedence over the config
            if getattr(args, key) == parser.get_default(key):
                setattr(args, key, value)
    if args.fm_weights is None:
        parser.error("--fm_weights is required (path or URL of the DINOv3 weights)")
    return args


def compute_loss(pred, mask, args):
    if args.loss == "ce_ignore":
        return F.cross_entropy(pred, mask.long(), ignore_index=-1)
    one_hot = F.one_hot(mask.long(), num_classes=args.nb_classes).permute(0, 3, 1, 2)
    return F.binary_cross_entropy_with_logits(pred, one_hot.float())


def train_one_epoch(model, loader, optimizer, scaler, epoch, args, device):
    model.train()
    optimizer.zero_grad()
    params = [p for p in model.parameters() if p.requires_grad]
    total, n = 0.0, 0
    for step, batch in enumerate(loader):
        # per-iteration lr schedule
        if step % args.accum_iter == 0:
            lr = adjust_learning_rate(optimizer, step / len(loader) + epoch, args)

        data = batch[0].to(device, non_blocking=True)
        mask = batch[-1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            pred = model(data)
            loss = compute_loss(pred, mask, args)

        loss_value = loss.item()
        if not np.isfinite(loss_value):
            raise ValueError(f"Loss is {loss_value}, stopping training")

        update = (step + 1) % args.accum_iter == 0
        scaler(
            loss / args.accum_iter,
            optimizer,
            args.clip_grad,
            params,
            update_grad=update,
        )
        if update:
            optimizer.zero_grad()

        total += loss_value
        n += 1
        if step % 50 == 0 and is_main_process():
            print(
                f"Epoch [{epoch}] [{step}/{len(loader)}] loss {loss_value:.4f} lr {lr:.2e}"
            )
    return all_reduce_mean(total / max(n, 1))


@torch.no_grad()
def evaluate(model, loader, args, device):
    model.eval()
    metric = JaccardIndex(
        task="multiclass",
        num_classes=args.nb_classes,
        average=args.miou_average,
        ignore_index=args.ignore_index,
    ).to(device)
    total, n = 0.0, 0
    for batch in loader:
        data = batch[0].to(device, non_blocking=True)
        mask = batch[-1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            pred = model(data)
            total += compute_loss(pred, mask, args).item()
            n += 1
        metric.update(pred.argmax(1), mask)
    # torchmetrics synchronises the confusion matrix across processes
    return {
        "mIoU": metric.compute().item() * 100,
        "loss": all_reduce_mean(total / max(n, 1)),
    }


def save_checkpoint(path, model, optimizer, scaler, epoch, args):
    if is_main_process():
        torch.save(
            {
                "model": model.trainable_state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": epoch,
                "args": vars(args),
            },
            path,
        )


def build_loader(dataset, train, args):
    if args.distributed:
        sampler = DistributedSampler(dataset, shuffle=train)
    else:
        sampler = RandomSampler(dataset) if train else SequentialSampler(dataset)
    return DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )


def log_stats(stats, log_path):
    if is_main_process():
        print(json.dumps(stats))
        with open(log_path, "a") as f:
            f.write(json.dumps(stats) + "\n")


def main(args):
    init_distributed_mode(args)
    device = torch.device("cuda")
    seed = args.seed + args.rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True
    if is_main_process():
        print(json.dumps(vars(args), indent=2))
        os.makedirs(args.output_dir, exist_ok=True)

    dataset_train, dataset_val, dataset_test = build_datasets(args)

    loader_train = build_loader(dataset_train, True, args)
    loader_val = build_loader(dataset_val, False, args)
    loader_test = build_loader(dataset_test, False, args)

    model = FMRefineSeg(
        num_classes=args.nb_classes,
        in_chans=args.in_chans,
        backbone=args.backbone,
        hub_repo=args.hub_repo,
        hub_source=args.hub_source,
        weights=args.fm_weights,
        token_out_dim=args.token_out_dim,
    ).to(device)

    model_without_ddp = model
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if is_main_process():
        print(f"trainable params (M): {n_params / 1e6:.3f}")
    if args.distributed:
        model = DistributedDataParallel(model, device_ids=[args.gpu])

    best_path = os.path.join(args.output_dir, "best.pth")
    log_path = os.path.join(args.output_dir, "log.txt")

    if args.eval:
        model_without_ddp.load_trainable(args.checkpoint)
        log_stats({"test": evaluate(model, loader_test, args, device)}, log_path)
        return

    optimizer = torch.optim.AdamW(
        [p for p in model_without_ddp.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = NativeScaler()

    best_miou = -1.0
    start = time.time()
    for epoch in range(args.epochs):
        if args.distributed:
            loader_train.sampler.set_epoch(epoch)
        train_loss = train_one_epoch(
            model, loader_train, optimizer, scaler, epoch, args, device
        )
        val = evaluate(model, loader_val, args, device)
        if val["mIoU"] > best_miou:
            best_miou = val["mIoU"]
            save_checkpoint(
                best_path, model_without_ddp, optimizer, scaler, epoch, args
            )
        log_stats(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val": val,
                "best_val_mIoU": best_miou,
            },
            log_path,
        )

    # test the checkpoint with the best validation mIoU
    if args.distributed:
        torch.distributed.barrier()
    model_without_ddp.load_trainable(best_path)
    log_stats({"test": evaluate(model, loader_test, args, device)}, log_path)
    if is_main_process():
        print(
            "Training time", str(datetime.timedelta(seconds=int(time.time() - start)))
        )


if __name__ == "__main__":
    main(parse_args())
