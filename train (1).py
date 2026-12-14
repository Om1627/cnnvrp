"""
train.py -- ViAR training pipeline (paper Sections 2.3 and A.2)

Stage 1  Supervised learning (teacher forcing on PyVRP/HGS expert sequences)
         - route-order shuffling + per-route reversal (Sec. 2.3)
         - Adam lr 1e-4, batch 32, 200 epochs, loss = Eq. (4)
Stage 2  Self-critical sequence training (SCST) on freshly generated instances
         - Adam lr 1e-5, batch 16, 50 epochs, 4,000 fresh instances / epoch
         - sampled rollout vs. greedy-rollout baseline, loss = Eq. (5)

A held-out validation split of the labelled data is used for model selection
(routing cost of greedy decoding, not imitation loss, as the paper argues).

Usage
-----
    # both stages, defaults follow the paper
    python train.py --data-dir data_cvrp100 --out-dir runs/viar100

    # only stage 1 / only stage 2
    python train.py --stage sl ...
    python train.py --stage rl --sl-ckpt runs/viar100/best_sl.pt ...

Expected files in --data-dir (written by generate_dataset.py):
    instances.npz, channels_dataset.npy
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from build_5ch_images import create_viar_image
from load_data import ViARInstanceDataset, collate_viar_batch
from pointer_decoder import ViARPointerDecoder
from transformer_encoder import ViARTransformerEncoder


# ======================================================================
# Model wrapper: CNN + Transformer encoder  ->  pointer decoder
# ======================================================================
class ViAR(nn.Module):
    def __init__(self, embedding_dim=128, rnn_type="GRU", dropout=0.1,
                 image_size=128, padding=4):
        super().__init__()
        self.encoder = ViARTransformerEncoder(
            embedding_dim=embedding_dim, dropout=dropout,
            image_size=image_size, padding=padding,
        )
        self.decoder = ViARPointerDecoder(
            embedding_dim=embedding_dim, hidden_dim=embedding_dim,
            rnn_type=rnn_type, dropout=dropout,
        )

    def encode(self, image, coords, norm_demands, amp=False):
        # bf16 autocast is applied to the encoder only; the decoder (with its
        # -inf masks and clipped logits) always runs in fp32.
        with torch.autocast(device_type=image.device.type, dtype=torch.bfloat16,
                            enabled=amp and image.device.type == "cuda"):
            emb = self.encoder(image, coords, norm_demands)
        return emb.float()


# ======================================================================
# Utilities
# ======================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def route_cost(coords, preds):
    """
    Euclidean length of the generated routes.
    coords: (B, N+1, 2); preds: (B, S) decoder output (the leading depot is
    implicit, -1 marks padding after a row has finished).
    """
    B = coords.size(0)
    seq = torch.cat([torch.zeros(B, 1, dtype=preds.dtype, device=preds.device), preds], dim=1)
    valid = seq >= 0
    idx = seq.clamp(min=0)
    pts = torch.gather(coords, 1, idx.unsqueeze(-1).expand(-1, -1, 2))
    step = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
    return (step * valid[:, 1:]).sum(dim=1)


def is_feasible(preds, num_customers):
    """Every customer visited exactly once (capacity is enforced by masking)."""
    visits = F.one_hot(preds.clamp(min=0), num_customers + 1) * (preds > 0).unsqueeze(-1)
    return (visits.sum(dim=1)[:, 1:] == 1).all(dim=1)


def make_split(n, val_frac, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def save_ckpt(path, model, opt, epoch, best, args, stage):
    tmp = str(path) + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None,
                "epoch": epoch, "best_val_cost": best, "stage": stage,
                "args": vars(args)}, tmp)
    os.replace(tmp, path)


def log_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def fmt_time(sec):
    h, r = divmod(int(sec), 3600)
    m, s = divmod(r, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


# ======================================================================
# Fresh-instance generator for the RL stage (AM/POMO distribution)
# ======================================================================
class FreshCVRP(Dataset):
    """Generates new random CVRP instances + their 5-channel images on the fly."""

    def __init__(self, n, num_customers, capacity, seed, size=128, padding=4):
        self.n, self.N, self.cap = n, num_customers, float(capacity)
        self.seed, self.size, self.padding = seed, size, padding
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        depot = rng.uniform(0, 1, size=(1, 2)).astype(np.float32)
        cust = rng.uniform(0, 1, size=(self.N, 2)).astype(np.float32)
        dem = rng.integers(1, 10, size=self.N).astype(np.float32)
        coords = np.vstack((depot, cust))
        full_dem = np.concatenate(([0.0], dem)).astype(np.float32)
        image, _ = create_viar_image(coords, full_dem, self.cap,
                                     size=self.size, padding=self.padding)
        return {
            "image": torch.from_numpy(image),
            "coords": torch.from_numpy(coords),
            "norm_demands": torch.from_numpy(full_dem / self.cap),
        }


# ======================================================================
# Evaluation
# ======================================================================
@torch.no_grad()
def evaluate(model, loader, device, amp, num_customers):
    """Validation: teacher-forced SL loss + greedy-decoded route cost."""
    model.eval()
    loss_sum, tokens = 0.0, 0
    costs, expert, feas = [], [], []
    for batch in loader:
        b = to_device(batch, device)
        emb = model.encode(b["image"], b["coords"], b["norm_demands"], amp)

        if "sequence" in b:
            logits, _ = model.decoder(emb, b["norm_demands"], target_sequence=b["sequence"])
            targets = b["sequence"][:, 1:]
            loss_sum += F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                        targets.reshape(-1), ignore_index=-1,
                                        reduction="sum").item()
            tokens += (targets >= 0).sum().item()

        _, preds = model.decoder(emb, b["norm_demands"], decode_type="greedy")
        costs.append(route_cost(b["coords"], preds).cpu())
        feas.append(is_feasible(preds, num_customers).cpu())
        if "expert_cost" in b:
            expert.append(b["expert_cost"].cpu())

    costs, feas = torch.cat(costs), torch.cat(feas)
    out = {
        "val_loss": loss_sum / max(tokens, 1),
        "val_cost": costs.mean().item(),
        "val_feasible": feas.float().mean().item(),
    }
    if expert:
        out["val_expert_cost"] = torch.cat(expert).mean().item()
        out["val_gap_pct"] = 100.0 * (out["val_cost"] / out["val_expert_cost"] - 1.0)
    return out


@torch.no_grad()
def evaluate_sampling(model, loader, device, amp, samples):
    """Paper's inference protocol: sample S solutions per instance, keep the best."""
    model.eval()
    best_costs, expert = [], []
    for batch in loader:
        b = to_device(batch, device)
        B = b["coords"].size(0)
        emb = model.encode(b["image"], b["coords"], b["norm_demands"], amp)
        emb_r = emb.repeat_interleave(samples, dim=0)
        dem_r = b["norm_demands"].repeat_interleave(samples, dim=0)
        coords_r = b["coords"].repeat_interleave(samples, dim=0)
        _, preds = model.decoder(emb_r, dem_r, decode_type="sampling")
        cost = route_cost(coords_r, preds).view(B, samples)
        best_costs.append(cost.min(dim=1).values.cpu())
        if "expert_cost" in b:
            expert.append(b["expert_cost"].cpu())
    best_costs = torch.cat(best_costs)
    out = {f"val_best_of_{samples}": best_costs.mean().item()}
    if expert:
        e = torch.cat(expert).mean().item()
        out[f"val_best_of_{samples}_gap_pct"] = 100.0 * (out[f"val_best_of_{samples}"] / e - 1.0)
    return out


# ======================================================================
# Stage 1: supervised imitation learning
# ======================================================================
def run_sl(model, train_loader, val_loader, device, args, num_customers, out_dir):
    opt = torch.optim.Adam(model.parameters(), lr=args.sl_lr)
    start_epoch, best = 0, float("inf")
    last_path = out_dir / "last_sl.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, best = ck["epoch"] + 1, ck["best_val_cost"]
        print(f"[SL] resumed from epoch {start_epoch}")

    t_stage = time.time()
    for epoch in range(start_epoch, args.sl_epochs):
        model.train()
        t0, run_loss, n_ok, n_skip = time.time(), 0.0, 0, 0
        for batch in train_loader:
            b = to_device(batch, device)
            emb = model.encode(b["image"], b["coords"], b["norm_demands"], args.amp)
            logits, _ = model.decoder(emb, b["norm_demands"], target_sequence=b["sequence"])
            targets = b["sequence"][:, 1:]
            # Eq. (4): mean over time steps of -log p(y*_t | y*_<t, x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-1)
            if not torch.isfinite(loss):
                n_skip += 1          # an expert action was masked -> bad label
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            run_loss += loss.item()
            n_ok += 1

        metrics = evaluate(model, val_loader, device, args.amp, num_customers)
        rec = {"stage": "sl", "epoch": epoch + 1, "train_loss": run_loss / max(n_ok, 1),
               "skipped_batches": n_skip, "epoch_sec": time.time() - t0, **metrics}
        log_jsonl(out_dir / "log.jsonl", rec)

        improved = metrics["val_cost"] < best
        if improved:
            best = metrics["val_cost"]
            save_ckpt(out_dir / "best_sl.pt", model, None, epoch, best, args, "sl")
        save_ckpt(last_path, model, opt, epoch, best, args, "sl")

        done = epoch + 1 - start_epoch
        eta = (time.time() - t_stage) / done * (args.sl_epochs - epoch - 1)
        print(f"[SL {epoch + 1:3d}/{args.sl_epochs}] train {rec['train_loss']:.4f} | "
              f"val loss {metrics['val_loss']:.4f} | val cost {metrics['val_cost']:.4f}"
              + (f" (gap {metrics['val_gap_pct']:+.2f}%)" if "val_gap_pct" in metrics else "")
              + f" | feas {metrics['val_feasible']:.3f} | {rec['epoch_sec']:.1f}s"
              + f"{' *' if improved else ''} | ETA {fmt_time(eta)}", flush=True)
    return best


# ======================================================================
# Stage 2: self-critical sequence training
# ======================================================================
def run_rl(model, val_loader, device, args, num_customers, capacity, out_dir):
    opt = torch.optim.Adam(model.parameters(), lr=args.rl_lr)
    fresh = FreshCVRP(args.rl_instances, num_customers, capacity,
                      seed=args.seed + 12345, size=args.image_size, padding=args.padding)
    loader = DataLoader(fresh, batch_size=args.rl_batch, shuffle=False, drop_last=True,
                        num_workers=args.rl_workers, pin_memory=device.type == "cuda",
                        persistent_workers=False)

    start_epoch, best = 0, float("inf")
    last_path = out_dir / "last_rl.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, best = ck["epoch"] + 1, ck["best_val_cost"]
        print(f"[RL] resumed from epoch {start_epoch}")
    else:
        # Reference point: the SL policy before any RL update.
        m = evaluate(model, val_loader, device, args.amp, num_customers)
        best = m["val_cost"]
        save_ckpt(out_dir / "best_rl.pt", model, None, -1, best, args, "rl")
        print(f"[RL] starting from SL policy: val cost {best:.4f}")

    t_stage = time.time()
    for epoch in range(start_epoch, args.rl_epochs):
        fresh.set_epoch(epoch)
        # Dropout off and BatchNorm statistics frozen: keeps the greedy baseline
        # and the sampled rollout on the same deterministic network, and keeps
        # small-batch (16) BN statistics from drifting.
        model.eval()
        t0 = time.time()
        sum_d = sum_b = sum_loss = 0.0
        n_it = 0
        for batch in loader:
            b = to_device(batch, device)
            nd = b["norm_demands"]
            emb = model.encode(b["image"], b["coords"], nd, args.amp)

            with torch.no_grad():                     # greedy baseline b
                _, greedy = model.decoder(emb.detach(), nd, decode_type="greedy")
                base = route_cost(b["coords"], greedy)

            logits, sampled = model.decoder(emb, nd, decode_type="sampling")
            d = route_cost(b["coords"], sampled).detach()

            logp = F.log_softmax(logits, dim=-1).gather(
                -1, sampled.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            logp = (logp * (sampled >= 0)).sum(dim=1)            # sum_t log p(a_t)

            # Eq. (5) with the sign fixed for a cost-minimisation problem:
            # gradient descent on adv * sum log p lowers the probability of
            # samples that are worse (longer) than the greedy baseline.
            adv = ((d - base) / (base + 1e-8)).detach()
            loss = (adv * logp).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            sum_d += d.mean().item()
            sum_b += base.mean().item()
            sum_loss += loss.item()
            n_it += 1
            if args.log_every and n_it % args.log_every == 0:
                print(f"    it {n_it:4d}/{len(loader)} sampled {sum_d / n_it:.4f} "
                      f"greedy {sum_b / n_it:.4f}", flush=True)

        metrics = evaluate(model, val_loader, device, args.amp, num_customers)
        rec = {"stage": "rl", "epoch": epoch + 1, "rl_loss": sum_loss / max(n_it, 1),
               "train_sampled_cost": sum_d / max(n_it, 1),
               "train_greedy_cost": sum_b / max(n_it, 1),
               "epoch_sec": time.time() - t0, **metrics}
        log_jsonl(out_dir / "log.jsonl", rec)

        improved = metrics["val_cost"] < best
        if improved:
            best = metrics["val_cost"]
            save_ckpt(out_dir / "best_rl.pt", model, None, epoch, best, args, "rl")
        save_ckpt(last_path, model, opt, epoch, best, args, "rl")

        done = epoch + 1 - start_epoch
        eta = (time.time() - t_stage) / done * (args.rl_epochs - epoch - 1)
        print(f"[RL {epoch + 1:3d}/{args.rl_epochs}] sampled {rec['train_sampled_cost']:.4f} | "
              f"greedy(train) {rec['train_greedy_cost']:.4f} | val cost {metrics['val_cost']:.4f}"
              + (f" (gap {metrics['val_gap_pct']:+.2f}%)" if "val_gap_pct" in metrics else "")
              + f" | {rec['epoch_sec']:.1f}s{' *' if improved else ''} | ETA {fmt_time(eta)}",
              flush=True)
    return best


# ======================================================================
# Main
# ======================================================================
def main():
    p = argparse.ArgumentParser(description="Train ViAR (SL stage then RL stage).")
    p.add_argument("--data-dir", default="data_cvrp100")
    p.add_argument("--out-dir", default="runs/viar_cvrp100")
    p.add_argument("--stage", choices=["sl", "rl", "both"], default="both")
    p.add_argument("--sl-ckpt", default=None, help="SL checkpoint to start RL from (default: out-dir/best_sl.pt)")
    p.add_argument("--resume", action="store_true", help="resume from last_sl.pt / last_rl.pt")
    p.add_argument("--seed", type=int, default=42)

    # split
    p.add_argument("--val-frac", type=float, default=0.1)

    # model
    p.add_argument("--rnn", choices=["GRU", "LSTM"], default="GRU")
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--padding", type=int, default=4)

    # stage 1 (paper A.2)
    p.add_argument("--sl-epochs", type=int, default=200)
    p.add_argument("--sl-batch", type=int, default=32)
    p.add_argument("--sl-lr", type=float, default=1e-4)
    p.add_argument("--sl-workers", type=int, default=0)

    # stage 2 (paper A.2)
    p.add_argument("--rl-epochs", type=int, default=50)
    p.add_argument("--rl-batch", type=int, default=16)
    p.add_argument("--rl-lr", type=float, default=1e-5)
    p.add_argument("--rl-instances", type=int, default=4000, help="fresh instances per RL epoch")
    p.add_argument("--rl-workers", type=int, default=4, help="processes generating fresh instances")
    p.add_argument("--log-every", type=int, default=50, help="RL progress print interval (iterations)")

    # misc
    p.add_argument("--val-batch", type=int, default=50)
    p.add_argument("--final-samples", type=int, default=128, help="best-of-S evaluation after RL (0 = skip)")
    p.add_argument("--grad-clip", type=float, default=1.0, help="0 disables")
    p.add_argument("--amp", action="store_true", help="bf16 autocast for CNN+Transformer (CUDA only)")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path, img_path = data_dir / "instances.npz", data_dir / "channels_dataset.npy"

    # ---------------- train / val split ----------------
    with np.load(npz_path) as z:
        n_total = len(z["depot"])
        num_customers = int(z["locations"].shape[1])
        capacity = float(np.atleast_1d(z["capacities"])[0])
    train_idx, val_idx = make_split(n_total, args.val_frac, args.seed)
    np.savez(out_dir / "split.npz", train=train_idx, val=val_idx)

    train_set = ViARInstanceDataset(npz_path, img_path, indices=train_idx,
                                    augment_routes=True, seed=args.seed)   # Sec. 2.3 augmentation
    val_set = ViARInstanceDataset(npz_path, img_path, indices=val_idx,
                                  augment_routes=False, seed=args.seed)
    train_loader = DataLoader(train_set, batch_size=args.sl_batch, shuffle=True,
                              collate_fn=collate_viar_batch, num_workers=args.sl_workers,
                              pin_memory=device.type == "cuda", drop_last=len(train_set) > args.sl_batch)
    val_loader = DataLoader(val_set, batch_size=args.val_batch, shuffle=False,
                            collate_fn=collate_viar_batch)

    model = ViAR(args.embedding_dim, args.rnn, args.dropout, args.image_size, args.padding).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device {device} | CVRP{num_customers} (Q={capacity:g}) | "
          f"train {len(train_set)} / val {len(val_set)} | params {n_params:,} | RNN {args.rnn}")
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    t_all = time.time()

    # ---------------- Stage 1 ----------------
    if args.stage in ("sl", "both"):
        best = run_sl(model, train_loader, val_loader, device, args, num_customers, out_dir)
        print(f"[SL] done. best val cost {best:.4f}")

    # ---------------- Stage 2 ----------------
    if args.stage in ("rl", "both"):
        sl_path = Path(args.sl_ckpt) if args.sl_ckpt else out_dir / "best_sl.pt"
        if not sl_path.exists():
            raise FileNotFoundError(f"SL checkpoint not found: {sl_path}")
        if not (args.resume and (out_dir / "last_rl.pt").exists()):
            model.load_state_dict(torch.load(sl_path, map_location=device)["model"])
        best = run_rl(model, val_loader, device, args, num_customers, capacity, out_dir)
        print(f"[RL] done. best val cost {best:.4f}")

        if args.final_samples > 0:
            model.load_state_dict(torch.load(out_dir / "best_rl.pt", map_location=device)["model"])
            small_val = DataLoader(val_set, batch_size=8, shuffle=False, collate_fn=collate_viar_batch)
            res = evaluate_sampling(model, small_val, device, args.amp, args.final_samples)
            print("[Final] " + " | ".join(f"{k}: {v:.4f}" for k, v in res.items()))
            log_jsonl(out_dir / "log.jsonl", {"stage": "final", **res})

    print(f"Total wall time: {fmt_time(time.time() - t_all)}")


if __name__ == "__main__":
    main()
