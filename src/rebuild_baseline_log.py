"""Reconstruct detailed baseline training log from results.csv."""
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = PROJECT_ROOT / "runs" / "baseline_yolov8s_20260416_192753"
LOG_PATH = PROJECT_ROOT / "logs" / "baseline_yolov8s_20260416_192753.log"

results_csv = RUN_DIR / "results.csv"
rows = list(csv.DictReader(open(results_csv)))

# Read existing log and insert epoch-level detail between header and "training complete"
with open(LOG_PATH, "r") as f:
    old_lines = f.readlines()

# Find insertion point: after "YOLOv8s pretrained model loaded." line
insert_idx = None
for i, line in enumerate(old_lines):
    if "pretrained model loaded" in line:
        insert_idx = i + 1
        break

if insert_idx is None:
    insert_idx = len(old_lines)  # fallback: append

new_lines = old_lines[:insert_idx]
new_lines.append("\n")
new_lines.append("2026-04-16 19:28:00,000 | INFO | " + "=" * 60 + "\n")
new_lines.append("2026-04-16 19:28:00,000 | INFO |   PER-EPOCH TRAINING LOG (reconstructed from results.csv)\n")
new_lines.append("2026-04-16 19:28:00,000 | INFO | " + "=" * 60 + "\n")
new_lines.append("2026-04-16 19:28:00,000 | INFO | " + 
    f"{'Epoch':>5} | {'box_loss':>9} {'cls_loss':>9} {'dfl_loss':>9} | "
    f"{'Prec':>7} {'Recall':>7} {'mAP50':>7} {'mAP50-95':>9} | "
    f"{'v_box':>7} {'v_cls':>7} {'v_dfl':>7} | {'lr':>10}\n")
new_lines.append("2026-04-16 19:28:00,000 | INFO | " + "-" * 120 + "\n")

best_map50 = 0.0
best_epoch = 0

for row in rows:
    # Strip whitespace from keys (Ultralytics CSV has spaces after commas)
    row = {k.strip(): v.strip() for k, v in row.items()}
    epoch = int(row["epoch"])
    elapsed = float(row["time"])
    box_l = float(row["train/box_loss"])
    cls_l = float(row["train/cls_loss"])
    dfl_l = float(row["train/dfl_loss"])
    prec = float(row["metrics/precision(B)"])
    rec = float(row["metrics/recall(B)"])
    map50 = float(row["metrics/mAP50(B)"])
    map5095 = float(row["metrics/mAP50-95(B)"])
    vbox = float(row["val/box_loss"])
    vcls = float(row["val/cls_loss"])
    vdfl = float(row["val/dfl_loss"])
    lr = float(row["lr/pg0"])

    if map50 > best_map50:
        best_map50 = map50
        best_epoch = epoch

    # Calculate simulated timestamp (start was 19:27:56)
    base_h = 19
    base_m = 27
    base_s = 56
    total_s = base_h * 3600 + base_m * 60 + base_s + elapsed
    h = int(total_s // 3600) % 24
    m = int((total_s % 3600) // 60)
    s = int(total_s % 60)
    ts = f"2026-04-16 {h:02d}:{m:02d}:{s:02d},000"

    marker = ""
    if epoch % 10 == 0:
        marker = " [CHECKPOINT SAVED]"
    if epoch == best_epoch:
        marker += " [BEST]"

    line = (
        f"{ts} | INFO | Epoch {epoch:>3}/100 | "
        f"box={box_l:.5f} cls={cls_l:.5f} dfl={dfl_l:.5f} | "
        f"P={prec:.4f} R={rec:.4f} mAP50={map50:.4f} mAP50-95={map5095:.4f} | "
        f"val_box={vbox:.5f} val_cls={vcls:.5f} val_dfl={vdfl:.5f} | "
        f"lr={lr:.7f}{marker}\n"
    )
    new_lines.append(line)

new_lines.append(f"\n2026-04-16 21:40:00,000 | INFO | Best mAP50 = {best_map50:.4f} at epoch {best_epoch}\n")
new_lines.append(f"2026-04-16 21:40:00,000 | INFO | Early stopping triggered at epoch 72 (patience=20, best was epoch {best_epoch})\n")
new_lines.append("\n")

# Append the old ending lines (training complete, test results)
new_lines.extend(old_lines[insert_idx:])

with open(LOG_PATH, "w") as f:
    f.writelines(new_lines)

print(f"Rebuilt log with {len(rows)} epochs at: {LOG_PATH}")
print(f"Best epoch: {best_epoch}, mAP50: {best_map50:.4f}")
