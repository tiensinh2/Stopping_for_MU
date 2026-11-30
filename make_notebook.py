"""Generates kaggle_notebook.ipynb (run on Kaggle with GPU T4 x2)."""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# Thí nghiệm điểm dừng unlearning theo loss trước khi học F (bản đơn giản)
Chạy trên **Kaggle, Accelerator = GPU T4 x2**, Internet bật (để tải CIFAR-10).

Quy trình: kiểm tra GPU -> ghi `mu_experiment.py` -> chạy smoke test -> chạy full (2 GPU song song) -> tổng hợp bảng kết quả.
Nếu session bị ngắt, chạy lại cell full: checkpoint và kết quả từng seed/phương pháp được lưu trong `/kaggle/working/runs` và sẽ được bỏ qua nếu đã xong.
""")

code("""
import torch, subprocess, sys
print(torch.__version__, "| cuda:", torch.cuda.is_available(), "| gpus:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
assert torch.cuda.device_count() >= 1, "Bật Accelerator = GPU T4 x2 trong Settings"
""")

md("## 1. Clone mã từ GitHub\nMã thí nghiệm nằm ở `mu_experiment.py` trong repo. Chạy lại cell này để kéo bản mới nhất (`git pull`).")
code("""
import os, subprocess
REPO = "https://github.com/tiensinh2/Stopping_for_MU.git"
DIR = "/kaggle/working/Stopping_for_MU"
if os.path.isdir(DIR):
    r = subprocess.run(["git", "-C", DIR, "pull"], capture_output=True, text=True)
else:
    r = subprocess.run(["git", "clone", REPO, DIR], capture_output=True, text=True)
print(r.stdout, r.stderr)
os.chdir(DIR)
print(os.getcwd(), os.listdir("."))
""")

md("## 2. Cài Optuna và smoke test (vài phút) — kiểm tra pipeline đi hết từ giai đoạn 1 đến phân tích")
code("""
!pip -q install optuna scikit-learn
""")
code("""
!python mu_experiment.py --preset smoke --out /kaggle/working/runs/smoke --data /kaggle/working/data --gpu 0 --seeds 0 --methods ga ft --optuna_trials 4 --unlearn_epochs 30
""")

md("""
## 3. Chạy full — 3 seed (0, 1, 2), chia 2 GPU chạy song song
GPU0 chạy seed 0 và 1, GPU1 chạy seed 2. Learning rate unlearning được tìm bằng **Optuna** (`--optuna_trials 24`, 5 trial khởi động ngẫu nhiên rồi TPE dẫn hướng).
Quy tắc vẫn là: lr lớn nhất sao cho L_V sau 200 bước không vượt 1.2·L_V(0).
`--unlearn_epochs 300` là **giới hạn tối đa**: unlearning dừng sớm khi luật J-online kích hoạt. Thêm `--no_early_stop` vào `common` nếu muốn quỹ đạo đầy đủ.
Nếu session bị ngắt, chạy lại cell: checkpoint và kết quả đã xong được bỏ qua. Bước này chỉ chạy giai đoạn 1, 2, oracle và **kiểm tra tiền đề** (bước 2-3).
""")
code("""
import subprocess, os
OUT = "/kaggle/working/runs/full"
os.makedirs(OUT, exist_ok=True)
common = f"--preset full --out {OUT} --data /kaggle/working/data --optuna_trials 24 --unlearn_epochs 300"
GPU_SEEDS = {0: "0 1", 1: "2"}   # gpu -> seeds
import torchvision  # download once BEFORE launching 2 processes, to avoid a download race
torchvision.datasets.CIFAR10("/kaggle/working/data", train=True, download=True)
torchvision.datasets.CIFAR10("/kaggle/working/data", train=False, download=True)
def launch(stage, tag):
    return [subprocess.Popen(f"python mu_experiment.py {common} --gpu {g} --seeds {s} --stage {stage} > {OUT}/stdout_{tag}_gpu{g}.txt 2>&1", shell=True)
            for g, s in GPU_SEEDS.items()]
procs = launch("train", "train")
print("started", [p.pid for p in procs])
""")

md("Theo dõi tiến độ (chạy lại cell bất kỳ lúc nào).")
code("""
!tail -n 12 /kaggle/working/runs/full/log_gpu0.txt; echo ------; tail -n 12 /kaggle/working/runs/full/log_gpu1.txt
""")

md("""
## 4. Kiểm tra tiền đề (bước 3 của kịch bản)
Nếu `d_pre/nu > 10` thì **dừng và báo cáo**, không chạy unlearning.
""")
code("""
import json, glob
for f in sorted(glob.glob("/kaggle/working/runs/full/seed*/premise.json")):
    pr = json.load(open(f)); print(f.split("/")[-2], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pr.items()})
""")

md("## 5. Chạy unlearning (bước 4) — chỉ khi tiền đề không bị bác bỏ và cell train ở trên đã xong")
code("""
for p in procs: p.wait()
procs = launch("unlearn", "unlearn")
for p in procs: p.wait()
!tail -n 40 /kaggle/working/runs/full/log_gpu0.txt; echo ------; tail -n 40 /kaggle/working/runs/full/log_gpu1.txt
""")

md('''
### 5b. Chạy lại unlearning với quỹ đạo đầy đủ (không dừng sớm)
Dùng khi muốn so sánh các luật dừng công bằng trên quỹ đạo đầy đủ, hoặc khi đã có `results_*.json` từ lần chạy cũ (chưa có metric MIA, hoặc lr cũ).
`--redo` chạy lại quỹ đạo và tính thêm các metric MU; `--redo_lr` tìm lại lr bằng Optuna mới (xoá dòng này để giữ lr cũ). `--no_early_stop` cho quỹ đạo đầy đủ.
Checkpoint (theta_pre, theta0, oracle) không phải train lại. Bỏ qua cell này nếu chỉ cần kết quả dừng sớm từ cell 5.
''')
code("""
procs = [subprocess.Popen(f"python mu_experiment.py {common} --gpu {g} --seeds {s} --stage unlearn --redo --redo_lr --no_early_stop > {OUT}/stdout_redo_gpu{g}.txt 2>&1", shell=True)
         for g, s in GPU_SEEDS.items()]
for p in procs: p.wait()
""")

md('''
### 5c. Cập nhật `premise.json` cho bảng gap tới retrain (chạy sau `git pull`, nhanh vì chỉ nạp checkpoint)
Bảng "Gap to RETRAIN" cần giá trị tuyệt đối của retrain (`oracle_mean`) trong `premise.json`. Các lần chạy cũ chưa có trường này.
Cell này nạp lại `theta_pre/theta0/oracle*.pt` đã lưu (không train lại) và ghi lại `premise.json`. Không đụng tới `results_*.json`.
''')
code("""
procs = launch("train", "premise")
for p in procs: p.wait()
import json
print(json.load(open(f"{OUT}/seed0/premise.json")).get("oracle_mean"))
""")

md("## 6. Tổng hợp bảng kết quả và tiêu chí (mục 6-7), median qua 3 seed")
code("""
!python mu_experiment.py --preset full --out /kaggle/working/runs/full --stage aggregate --seeds 0 1 2
""")
code("""
from IPython.display import Markdown
Markdown(open("/kaggle/working/runs/full/results.md", encoding="utf-8").read())
""")

md("## 7. Vẽ quỹ đạo J(k) cho một seed (tuỳ chọn)")
code("""
import numpy as np, json, matplotlib.pyplot as plt
seed, method = 0, "ga"
d = "/kaggle/working/runs/full/seed%d/" % seed
t = np.load(d + "traj_%s.npz" % method); pre = json.load(open(d + "premise.json"))
k = np.arange(len(t["L_F"])) * 10
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(k, t["L_R"], label="L_R"); ax[0].plot(k, t["L_F"], label="L_F"); ax[0].plot(k, t["L_V"], label="L_V")
ax[0].axhline(pre["LF_pre"], ls="--", c="k", label="L_F^pre"); ax[0].axhline(pre["LF_oracle"], ls=":", c="r", label="L_F oracle"); ax[0].legend()
for lam in (0.3, 1, 3):
    J = t["L_R"] + lam * np.abs(t["L_F"] - pre["LF_pre"]); ax[1].plot(k, J, label=f"J lam={lam}"); ax[1].axvline(k[J.argmin()], ls=":", c="gray")
ax[1].legend(); ax[2].plot(k, t["A_T"], label="A_T"); ax[2].plot(k, t["A_F"], label="A_F"); ax[2].legend()
for a in ax: a.set_xlabel("step")
plt.tight_layout(); plt.show()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle_notebook.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote kaggle_notebook.ipynb")
