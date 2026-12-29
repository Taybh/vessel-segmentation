import csv
import json
import math
import os
import time
from datetime import datetime

# On Apple GPUs (MPS), fall back to CPU for the few operations MPS does not
# support instead of crashing. Must be set BEFORE torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import SamProcessor

from dataset import create_datasets_and_loaders
from model import build_model, predict_masks
from losses import get_loss_function, dice_score, iou_score
from utils import (
    load_config,
    set_seed,
    get_device,
    count_parameters,
    save_checkpoint,
    load_checkpoint,
    set_rng_state,
    image_normalize_setting,
    describe_preprocessing,
)


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

class RunLogger:
    """Prints to the console (without breaking tqdm bars) and appends to a log file."""

    def __init__(self, log_file, fresh=True):
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        self.log_file = log_file
        if fresh:
            open(log_file, "w").close()   # start a clean log for a new run

    def __call__(self, message=""):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}" if message else ""
        tqdm.write(line)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")


def write_history_csv(path, history):
    if not history:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def plot_curves(history, best_epoch, out_path, title):
    """Loss curves + validation Dice/IoU, with the best epoch marked."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    epochs = [r["epoch"] for r in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, [r["train_loss"] for r in history], label="train loss")
    ax1.plot(epochs, [r["val_loss"] for r in history], label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.set_title("Loss")

    if "val_dice_global" in history[0]:
        ax2.plot(epochs, [r["val_dice_global"] for r in history], label="val Dice (global)")
    ax2.plot(epochs, [r["val_dice"] for r in history], label="val Dice (patch mean)")
    ax2.plot(epochs, [r["val_iou"] for r in history], label="val IoU")
    ax2.set_xlabel("epoch")
    ax2.set_ylim(0, 1)
    ax2.set_title("Validation overlap")

    for ax in (ax1, ax2):
        if best_epoch is not None:
            ax.axvline(best_epoch, linestyle="--", color="gray",
                       label=f"best checkpoint (epoch {best_epoch})")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def update_experiments_summary(path, summary):
    """One row per (method, loss). Re-running an experiment replaces its row."""
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [
                r for r in csv.DictReader(f)
                if not (r.get("fine_tune_method") == summary["fine_tune_method"]
                        and r.get("loss_name") == summary["loss_name"])
            ]
    rows.append(summary)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()),
                                extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Train / validation
# ---------------------------------------------------------------------------

def prepare(model, batch, device):
    """Prediction (B, 1, H, W) and ground truth (B, 1, H, W) for one batch."""
    gt = batch["ground_truth_mask"].float().to(device)
    if gt.ndim == 3:
        gt = gt.unsqueeze(1)
    pred = predict_masks(model, batch, device)
    if pred.shape[-2:] != gt.shape[-2:]:
        pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False)
    return pred, gt


def train_one_epoch(model, train_loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(train_loader, desc="Training", leave=False):
        predicted_masks, ground_truth_masks = prepare(model, batch, device)
        loss = loss_fn(predicted_masks, ground_truth_masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def validate_one_epoch(model, val_loader, loss_fn, device, threshold=0.5):
    """
    Returns val loss (mean over batches), per-patch mean Dice / IoU, and the
    GLOBAL Dice / precision / recall (TP, FP, FN summed over all validation
    patches first). Global Dice is stable with empty patches, which only add
    their false positives.
    """
    model.eval()
    total_loss = total_dice = total_iou = total_pred_fg = total_gt_fg = 0.0
    tp = fp = fn = 0.0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            predicted_masks, ground_truth_masks = prepare(model, batch, device)

            loss = loss_fn(predicted_masks, ground_truth_masks)
            total_loss += loss.item()

            total_dice += dice_score(predicted_masks, ground_truth_masks, threshold)
            total_iou += iou_score(predicted_masks, ground_truth_masks, threshold)

            pred_bin = (torch.sigmoid(predicted_masks) > threshold).float()
            tp += (pred_bin * ground_truth_masks).sum().item()
            fp += (pred_bin * (1 - ground_truth_masks)).sum().item()
            fn += ((1 - pred_bin) * ground_truth_masks).sum().item()
            total_pred_fg += pred_bin.mean().item()
            total_gt_fg += ground_truth_masks.mean().item()

    n = len(val_loader)
    return {
        "val_loss": total_loss / n,
        "val_dice": total_dice / n,
        "val_iou": total_iou / n,
        "val_dice_global": 2 * tp / max(2 * tp + fp + fn, 1.0),
        "val_precision_global": tp / max(tp + fp, 1.0),
        "val_recall_global": tp / max(tp + fn, 1.0),
        "val_pred_fg": total_pred_fg / n,
        "val_gt_fg": total_gt_fg / n,
    }


# ---------------------------------------------------------------------------
# One experiment = one (fine-tune method, loss) combination
# ---------------------------------------------------------------------------

# checkpoint selection: metric name -> True if higher is better
SELECTION_METRICS = {"val_dice_global": True, "val_dice": True, "val_loss": False}


def run_experiment(config, fine_tune_method, loss_name, train_loader, val_loader,
                   n_train_patches, n_val_patches, device):

    epochs = int(config["epochs"])
    threshold = config.get("threshold", 0.5)
    metric = config.get("best_checkpoint_metric", "val_loss")      # as before: lowest val loss
    if metric not in SELECTION_METRICS:
        raise ValueError(f"best_checkpoint_metric must be one of {list(SELECTION_METRICS)}")
    higher_is_better = SELECTION_METRICS[metric]
    patience = config.get("early_stopping_patience")          # None / 0 = no early stopping
    patience = int(patience) if patience else None

    def better(a, b):
        return a > b + 1e-4 if higher_is_better else a < b - 1e-4

    run_dir = os.path.join(config["checkpoint_dir"], fine_tune_method, loss_name)
    best_path = os.path.join(run_dir, "best_model.pt")
    last_path = os.path.join(run_dir, "last_model.pt")
    history_csv = os.path.join(run_dir, "history.csv")
    curves_png = os.path.join(run_dir, "curves.png")
    summary_json = os.path.join(run_dir, "summary.json")

    resume = bool(config.get("resume", False)) and os.path.exists(last_path)
    log = RunLogger(os.path.join(run_dir, "training_log.txt"), fresh=not resume)

    # Same seed for every experiment -> same init / data order / dropout -> fair comparison
    set_seed(config["seed"])

    loss_fn = get_loss_function(loss_name)
    model = build_model(config, fine_tune_method).to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(config["learning_rate"])   # float(): YAML reads "1e-4" as text
    )
    n_trainable, n_total = count_parameters(model)

    start_epoch = 0
    best_score = -float("inf") if higher_is_better else float("inf")
    best_epoch = None
    history = []
    stopped_early = False

    if resume:
        ckpt = load_checkpoint(last_path)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"]
        history = ckpt["history"] or []
        set_rng_state(ckpt.get("rng_state"))
        for r in history:                       # rebuild the best so far from the history
            if r.get(metric) is not None and better(r[metric], best_score):
                best_score, best_epoch = r[metric], r["epoch"]

    # ---------------- header ----------------
    log("=" * 90)
    log(f"EXPERIMENT: {fine_tune_method} + {loss_name}")
    log("=" * 90)
    log(f"Model:              {config['model_name']}")
    log(f"Preprocessing:      {config.get('_preprocessing', '')}")
    log(f"Trainable params:   {n_trainable:,} / {n_total:,} ({100 * n_trainable / n_total:.3f}%)")
    log(f"Mask decoder:       {'trained' if config.get('train_mask_decoder', False) else 'frozen'}")
    log(f"Prompt mode:        {config.get('prompt_mode', 'gt_box')}")
    log(f"Learning rate:      {config['learning_rate']}")
    log(f"Epochs:             max {epochs}, early stopping "
        f"{f'after {patience} epochs without improvement' if patience else 'off'}")
    log(f"Best checkpoint by: {metric} ({'higher' if higher_is_better else 'lower'} is better)")
    log(f"Batch size:         {config['batch_size']}")
    log(f"Train / val patches:{n_train_patches:>7,} / {n_val_patches:,}")
    log(f"Seed:               {config['seed']}")
    log(f"Device:             {device}")
    log(f"Output dir:         {run_dir}")
    if resume:
        log(f"RESUMING from {last_path}: {start_epoch} epochs done, "
            f"best {metric} {best_score:.6f} at epoch {best_epoch}")
    elif os.path.exists(last_path):
        log("NOTE: an old last_model.pt exists but resume=false -> starting from scratch and overwriting it")
    log("-" * 90)

    if start_epoch >= epochs:
        log(f"Already completed {start_epoch}/{epochs} epochs -> nothing to train.")
    else:
        run_start = time.time()

        for epoch in range(start_epoch, epochs):
            epoch_start = time.time()

            train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            val = validate_one_epoch(model, val_loader, loss_fn, device, threshold)
            val_loss = val["val_loss"]
            score = val[metric]

            epoch_time = time.time() - epoch_start

            if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
                log(f"WARNING: non-finite loss at epoch {epoch + 1} "
                    f"(train {train_loss}, val {val_loss}) - learning rate may be too high")

            prev_best, prev_best_epoch = best_score, best_epoch
            is_best = math.isfinite(score) and better(score, best_score)
            if is_best:
                best_score, best_epoch = score, epoch + 1

            row = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                **val,
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_time_s": round(epoch_time, 1),
                "is_best": is_best,
            }
            history.append(row)
            write_history_csv(history_csv, history)

            # ---------------- per-epoch line ----------------
            if is_best:
                best_info = ("* NEW BEST (first)" if prev_best_epoch is None else
                             f"* NEW BEST ({metric} {prev_best:.5f} -> {score:.5f})")
            else:
                best_info = (f"best {metric} {best_score:.5f} @ epoch {best_epoch} "
                             f"({epoch + 1 - best_epoch} epochs ago)")

            log(
                f"Epoch {epoch + 1:03d}/{epochs} | "
                f"train {train_loss:.5f} | val {val_loss:.5f} | "
                f"Dice glob {val['val_dice_global']:.4f} (P {val['val_precision_global']:.3f} "
                f"R {val['val_recall_global']:.3f}) | Dice mean {val['val_dice']:.4f} | "
                f"pred fg {100 * val['val_pred_fg']:.2f}% (GT {100 * val['val_gt_fg']:.2f}%) | "
                f"{epoch_time:.0f}s | {best_info}"
            )

            if val["val_gt_fg"] > 0 and val["val_pred_fg"] < 0.1 * val["val_gt_fg"]:
                log("   WARNING: model predicts <10% of the GT foreground -> collapsing towards empty masks?")
            if val["val_pred_fg"] > 0.5:
                log("   WARNING: model predicts >50% of pixels as vessel -> collapsing towards all-foreground?")

            # ---------------- checkpoints ----------------
            ckpt_kwargs = dict(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                loss_name=loss_name,
                fine_tune_method=fine_tune_method,
                best_val_loss=best_score if metric == "val_loss" else None,
                best_epoch=best_epoch,
                history=history,
                val_metrics=val,
            )
            if is_best:
                save_checkpoint(best_path, **ckpt_kwargs)
                log(f"   -> saved best_model.pt (epoch {epoch + 1}, {metric} {score:.5f})")
            save_checkpoint(last_path, **ckpt_kwargs)   # overwritten every epoch, used for resuming

            plot_curves(history, best_epoch, curves_png, f"{fine_tune_method} + {loss_name}")

            # ---------------- early stopping ----------------
            if patience and best_epoch is not None and (epoch + 1 - best_epoch) >= patience:
                stopped_early = True
                log(f"EARLY STOPPING at epoch {epoch + 1}: no improvement of {metric} "
                    f"for {patience} epochs (best at epoch {best_epoch}).")
                break

        log(f"Training time this session: {(time.time() - run_start) / 60:.1f} min")

    # ---------------- summary ----------------
    best_row = next(r for r in history if r["epoch"] == best_epoch)
    last_row = history[-1]

    summary = {
        "fine_tune_method": fine_tune_method,
        "loss_name": loss_name,
        "model_name": config["model_name"],
        "prompt_mode": config.get("prompt_mode", "gt_box"),
        "train_mask_decoder": bool(config.get("train_mask_decoder", False)),
        "learning_rate": config["learning_rate"],
        "trainable_params": n_trainable,
        "selection_metric": metric,
        "epochs_completed": last_row["epoch"],
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_val_dice_global": best_row["val_dice_global"],
        "best_val_dice": best_row["val_dice"],
        "best_val_loss": best_row["val_loss"],
        "best_train_loss": best_row["train_loss"],
        "final_val_dice_global": last_row["val_dice_global"],
        "final_train_loss": last_row["train_loss"],
        "best_checkpoint": best_path,
        "last_checkpoint": last_path,
    }

    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    log("-" * 90)
    log(f"SUMMARY {fine_tune_method} + {loss_name}")
    log(f"  Best checkpoint:  epoch {best_epoch}/{last_row['epoch']} -> {best_path}")
    log(f"    val Dice global {best_row['val_dice_global']:.4f} | val Dice mean {best_row['val_dice']:.4f} "
        f"| val loss {best_row['val_loss']:.5f} | train loss {best_row['train_loss']:.5f}")
    log(f"  Final epoch:      val Dice global {last_row['val_dice_global']:.4f} "
        f"| train loss {last_row['train_loss']:.5f}")
    if stopped_early:
        log(f"  Stopped early after {last_row['epoch']} epochs.")
    log("=" * 90)
    log()

    update_experiments_summary(
        os.path.join(config["checkpoint_dir"], "experiments_summary.csv"), summary
    )
    return summary


def main():
    config = load_config("config.yaml")
    set_seed(config["seed"])

    device = get_device()   # prints cuda / mps / cpu

    # ---------------- device-dependent settings ----------------
    # CUDA (Linux server): the real runs.
    #   preload=True  -> all volumes in RAM; on Linux the DataLoader workers
    #                    share that memory, so this is fast.
    # Mac (mps) / CPU:  short debug runs only.
    #   preload=False -> one cached volume (old way). On macOS each worker
    #                    would otherwise get its own copy of all volumes, which is slow.
    #   epochs        -> limited to `debug_epochs`
    #   output        -> separate "<checkpoint_dir>_debug" folder, so debug
    #                    results never mix with the CUDA results.
    preload_setting = config.get("preload_volumes", "auto")
    if preload_setting == "auto":
        preload = device == "cuda"
    else:
        preload = bool(preload_setting)

    if device != "cuda":
        debug_epochs = config.get("debug_epochs", 2)
        if debug_epochs:
            config["epochs"] = min(int(config["epochs"]), int(debug_epochs))
        config["checkpoint_dir"] = config["checkpoint_dir"].rstrip("/") + "_debug"
        print(f"DEBUG MODE ({device}): epochs={config['epochs']}, "
              f"output -> {config['checkpoint_dir']}")

    print(f"preload_volumes = {preload} ({preload_setting!r} in config)")

    processor = SamProcessor.from_pretrained(config["model_name"])
    image_normalize = image_normalize_setting(config)
    config["_preprocessing"] = describe_preprocessing(processor, image_normalize)
    print(f"Model: {config['model_name']} | {config['_preprocessing']}")

    train_dataset, val_dataset, train_loader, val_loader = create_datasets_and_loaders(
        data_dir=config["data_dir"],
        processor=processor,
        val_ratio=config["val_ratio"],
        seed=config["seed"],
        patch_size=config["patch_size"],
        step=config["step"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        positive_only=config["positive_only"],
        min_mask_sum=config["min_mask_sum"],
        preload=preload,
        prompt_mode=config.get("prompt_mode", "gt_box"),
        image_normalize=image_normalize,
    )

    summaries = []
    for fine_tune_method in config["fine_tune_methods"]:
        for loss_name in config["loss_names"]:
            summaries.append(
                run_experiment(
                    config, fine_tune_method, loss_name,
                    train_loader, val_loader,
                    len(train_dataset), len(val_dataset),
                    device,
                )
            )

    # final overview of all experiments
    print("\n" + "=" * 90)
    print(f"{'method':<10}{'loss':<16}{'epochs':>7}{'best ep':>8}{'val Dice glob':>15}{'val Dice mean':>15}")
    print("-" * 90)
    for s_ in summaries:
        print(f"{s_['fine_tune_method']:<10}{s_['loss_name']:<16}{s_['epochs_completed']:>7}{s_['best_epoch']:>8}"
              f"{s_['best_val_dice_global']:>15.4f}{s_['best_val_dice']:>15.4f}")
    print("=" * 90)
    print(f"Saved to {os.path.join(config['checkpoint_dir'], 'experiments_summary.csv')}")


if __name__ == "__main__":
    main()
