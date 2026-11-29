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
## 3. Chạy full — 1 seed (seed 0), 1 GPU
Learning rate unlearning được tìm bằng **Optuna** (`--optuna_trials 12`). Quy tắc vẫn là: lr lớn nhất sao cho L_V sau 200 bước không vượt 1.2·L_V(0).
`--unlearn_epochs 300` là **giới hạn tối đa**: unlearning dừng sớm khi luật J-online kích hoạt. Thêm `--no_early_stop` nếu muốn quỹ đạo đầy đủ.
Nếu session bị ngắt, chạy lại cell: checkpoint và kết quả đã xong được bỏ qua. Bước này chỉ chạy giai đoạn 1, 2, oracle và **kiểm tra tiền đề** (bước 2-3).
""")
code("""
import subprocess, os
OUT = "/kaggle/working/runs/full"
os.makedirs(OUT, exist_ok=True)
common = f"--preset full --out {OUT} --data /kaggle/working/data --seeds 0 --gpu 0 --optuna_trials 12 --unlearn_epochs 300"
proc = subprocess.Popen(f"python mu_experiment.py {common} --stage train > {OUT}/stdout_train.txt 2>&1", shell=True)
print("started", proc.pid)
""")

md("Theo dõi tiến độ (chạy lại cell bất kỳ lúc nào).")
code("""
!tail -n 20 /kaggle/working/runs/full/log_gpu0.txt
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
proc.wait()
!python mu_experiment.py {common} --stage unlearn 2>&1 | tail -n 80
""")

md('''
### 5b. Tính lại kết quả cũ với metric MU mới (MIA, RMIA, JS)
Dùng khi đã có `results_*.json` từ lần chạy trước (chưa có metric MIA). `--redo` giữ nguyên lr đã chọn, chạy lại quỹ đạo và tính thêm các metric.
Thêm `--no_early_stop` để có quỹ đạo đầy đủ (so sánh các luật công bằng). Bỏ qua cell này nếu vừa chạy cell 5 trên bản code mới.
''')
code("""
!python mu_experiment.py {common} --stage unlearn --redo --no_early_stop 2>&1 | tail -n 40
""")

md("## 6. Tổng hợp bảng kết quả và tiêu chí (mục 6-7)")
code("""
!python mu_experiment.py --preset full --out /kaggle/working/runs/full --stage aggregate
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
