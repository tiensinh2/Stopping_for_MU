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
Chạy trên **Kaggle, Accelerator = GPU T4 x2**, Internet bật (để tải CIFAR-10 và clone GitHub).

Luồng chạy: kiểm tra GPU -> clone repo -> smoke test -> **train (θ_pre, θ0, 3 oracle = retrain) + kiểm tra tiền đề** -> **unlearning 4 phương pháp (quỹ đạo đầy đủ)**
-> tổng hợp (`results.md`, `results_all.csv`) -> biểu đồ gap tới retrain -> bảng tóm tắt -> nén kết quả để tải về.

Nếu session bị ngắt: chạy lại các cell từ đầu, checkpoint và kết quả đã xong trong `/kaggle/working/runs/full` sẽ được bỏ qua.
**Retrain** = 3 model fine-tune từ θ_pre chỉ trên R2 (không có F); mọi "gap" đều đo so với trung bình của 3 model này.
""")

code("""
import torch
print(torch.__version__, "| cuda:", torch.cuda.is_available(), "| gpus:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
assert torch.cuda.device_count() >= 1, "Bật Accelerator = GPU T4 x2 trong Settings"
""")

md("## 1. Clone mã từ GitHub và cài thư viện\nChạy lại cell này để kéo bản mới nhất (`git pull`).")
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
code("""
!pip -q install optuna scikit-learn
""")

md("## 2. Smoke test (vài phút) — kiểm tra pipeline đi hết từ giai đoạn 1 đến phân tích")
code("""
!python mu_experiment.py --preset smoke --out /kaggle/working/runs/smoke --data /kaggle/working/data --gpu 0 --seeds 0 --methods ga ft --optuna_trials 4 --unlearn_epochs 30 --no_early_stop
""")

md("""
## 3. Cấu hình chạy full
- 3 seed (0, 1, 2): GPU0 chạy seed 0 và 1, GPU1 chạy seed 2.
- lr unlearning tìm bằng **Optuna** (24 trial): lr lớn nhất sao cho L_V sau 200 bước không vượt 1.2·L_V(0).
- `--unlearn_epochs 300` là **giới hạn tối đa** (1 epoch = 1 lượt qua F = 4 bước, tức 1.200 bước).
- `EARLY_STOP = False`: chạy đủ quỹ đạo rồi mới chọn điểm dừng (offline) để so sánh các luật công bằng. `Jonline` vẫn được mô phỏng trên quỹ đạo này. Đặt `True` nếu muốn dừng thật khi J-online kích hoạt (quỹ đạo sẽ bị cắt).
""")
code("""
import subprocess, os, json, glob
OUT = "/kaggle/working/runs/full"
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
METHODS = ["ga", "ft", "salun", "scrub"]
GPU_SEEDS = {0: "0 1", 1: "2"}   # gpu -> seeds
EARLY_STOP = False
common = f"--preset full --out {OUT} --data /kaggle/working/data --optuna_trials 24 --unlearn_epochs 300" + ("" if EARLY_STOP else " --no_early_stop")
import torchvision  # download once BEFORE launching 2 processes, to avoid a download race
torchvision.datasets.CIFAR10("/kaggle/working/data", train=True, download=True)
torchvision.datasets.CIFAR10("/kaggle/working/data", train=False, download=True)
def launch(stage, tag, extra=""):
    return [subprocess.Popen(f"python mu_experiment.py {common} {extra} --gpu {g} --seeds {s} --stage {stage} > {OUT}/stdout_{tag}_gpu{g}.txt 2>&1", shell=True)
            for g, s in GPU_SEEDS.items()]
print(common)
""")

md("## 4. Train: giai đoạn 1, 2, 3 oracle (retrain) và kiểm tra tiền đề\nBước này luôn ghi lại `premise.json` (kể cả khi checkpoint đã có) và `oracle_mu.npy`, nên chạy lại là có đủ dữ liệu cho bảng gap tới retrain.")
code("""
procs = launch("train", "train")
print("started", [p.pid for p in procs])
""")
md("Theo dõi tiến độ (chạy lại cell bất kỳ lúc nào).")
code("""
!tail -n 12 /kaggle/working/runs/full/log_gpu0.txt; echo ------; tail -n 12 /kaggle/working/runs/full/log_gpu1.txt
""")

md("### Kiểm tra tiền đề (mục 5.1)\nNếu `d_pre/nu > 10` thì dừng và báo cáo: seed đó sẽ tự động bị bỏ qua unlearning.")
code("""
for p in procs: p.wait()
for f in sorted(glob.glob(f"{OUT}/seed*/premise.json")):
    pr = json.load(open(f))
    print(f.split("/")[-2], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pr.items() if k not in ("oracle_mia", "oracle_mean")})
    print("    retrain (oracle) mean:", {k: round(v, 3) for k, v in pr.get("oracle_mean", {}).items()})
""")

md("## 5. Unlearning 4 phương pháp (ga, ft, salun, scrub)\nMỗi phương pháp: tìm lr bằng Optuna, chạy quỹ đạo, tính mọi chỉ số (gap tới retrain, MIA, RMIA, JS) tại từng luật dừng.")
code("""
procs = launch("unlearn", "unlearn")
for p in procs: p.wait()
!tail -n 25 /kaggle/working/runs/full/log_gpu0.txt; echo ------; tail -n 25 /kaggle/working/runs/full/log_gpu1.txt
""")

md('''
### 5b. (Tuỳ chọn) Chạy lại unlearning khi đã có `results_*.json` cũ
`--redo` tính lại quỹ đạo và toàn bộ metric; `--redo_lr` tìm lại lr bằng Optuna (bỏ `--redo_lr` để giữ lr cũ).
Cell 5 bỏ qua phương pháp đã có kết quả, nên chỉ chạy cell này khi muốn ghi đè.
''')
code("""
procs = launch("unlearn", "redo", extra="--redo --redo_lr")
for p in procs: p.wait()
""")

md("## 6. Tổng hợp: `results.md` và `results_all.csv`\n`results.md` có bảng chính, bảng MIA/RMIA/JS, và bảng **Gap to RETRAIN** (loss và accuracy trên R, F, V, T) cho từng phương pháp, cùng tiêu chí mục 7. `results_all.csv` có mọi chỉ số theo từng seed.")
code("""
!python mu_experiment.py --preset full --out /kaggle/working/runs/full --stage aggregate --seeds 0 1 2
""")
code("""
from IPython.display import Markdown
Markdown(open(f"{OUT}/results.md", encoding="utf-8").read())
""")

md("## 7. Bảng tóm tắt gap tới retrain (median qua seed)\nMỗi dòng là một luật dừng; `gap_*` là |giá trị − retrain|. `rollback` = quay về θ_pre.")
code("""
import pandas as pd
from IPython.display import display
df = pd.read_csv(f"{OUT}/results_all.csv")
order = ["none", "K100", "K300", "K1000", "heldout", "rollback", "J_l0.3", "J_l1", "J_l3", "Jonline", "oracle_best"]
df["rule"] = pd.Categorical(df["rule"], [r for r in order if r in set(df["rule"])], ordered=True)
cols = [c for c in ["k", "dF_nu", "regret", "gap_L_R", "gap_L_F", "gap_L_V", "gap_L_T", "gap_A_R", "gap_A_F", "gap_A_V", "gap_A_T",
                    "mia_eff", "loss_auc", "rmia_auc", "rmia_tpr", "js_F"] if c in df]
for m in df["method"].unique():
    print("=== method:", m)
    display(df[df.method == m].groupby("rule", observed=True)[cols].median().round(3))
""")

md("## 8. Biểu đồ gap tới retrain theo bước unlearning\nHàng 1: d_F/ν (khoảng cách loss từng mẫu trên F tới retrain, thang log). Hàng 2-3: |A_F − A_F(retrain)| và |A_T − A_T(retrain)|. Mỗi màu là một seed; đường chấm dọc = điểm J-argmin (λ=1), đường nét đứt dọc = oracle-best, đường ngang nét đứt = rollback.")
code("""
import numpy as np, matplotlib.pyplot as plt
fig, axes = plt.subplots(3, len(METHODS), figsize=(4.6 * len(METHODS), 10), squeeze=False)
for ci, m in enumerate(METHODS):
    for si, s in enumerate(SEEDS):
        d = f"{OUT}/seed{s}/"
        if not (os.path.exists(d + f"traj_{m}.npz") and os.path.exists(d + f"results_{m}.json") and os.path.exists(d + "premise.json")):
            continue
        t, pr, res = np.load(d + f"traj_{m}.npz"), json.load(open(d + "premise.json")), json.load(open(d + f"results_{m}.json"))
        x, c = np.arange(len(t["L_F"])) * 10, f"C{si}"
        om = pr.get("oracle_mean", {})
        if os.path.exists(d + "oracle_mu.npy"):
            dF = np.abs(t["ell"] - np.load(d + "oracle_mu.npy")).mean(1) / pr["nu"]
            axes[0, ci].plot(x, dF, c=c, label=f"seed {s}")
            axes[0, ci].axhline(res["rules"]["rollback"]["dF_nu"], c=c, ls="--", lw=0.8)
        if "A_F" in om:
            axes[1, ci].plot(x, np.abs(t["A_F"] - om["A_F"]), c=c)
            axes[2, ci].plot(x, np.abs(t["A_T"] - om["A_T"]), c=c)
        for r in range(3):
            axes[r, ci].axvline(res["rules"]["J_l1"]["k"], c=c, ls=":")
            axes[r, ci].axvline(res["rules"]["oracle_best"]["k"], c=c, ls="--", alpha=0.35)
    axes[0, ci].set_title(m); axes[0, ci].set_yscale("log")
    for r in range(3): axes[r, ci].set_xlabel("unlearning step")
axes[0, 0].set_ylabel("d_F / nu  (gap tới retrain)"); axes[1, 0].set_ylabel("|A_F - A_F retrain|"); axes[2, 0].set_ylabel("|A_T - A_T retrain|")
axes[0, 0].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/gap_vs_step.png", dpi=130); plt.show()
""")

md("## 9. Quỹ đạo loss và J(k) cho một seed (tuỳ chọn)")
code("""
seed, method = 0, "ga"
d = f"{OUT}/seed{seed}/"
t = np.load(d + f"traj_{method}.npz"); pre = json.load(open(d + "premise.json"))
k = np.arange(len(t["L_F"])) * 10
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(k, t["L_R"], label="L_R"); ax[0].plot(k, t["L_F"], label="L_F"); ax[0].plot(k, t["L_V"], label="L_V")
ax[0].axhline(pre["LF_pre"], ls="--", c="k", label="L_F^pre"); ax[0].axhline(pre["LF_oracle"], ls=":", c="r", label="L_F retrain"); ax[0].set_yscale("log"); ax[0].legend()
for lam in (0.3, 1, 3):
    J = t["L_R"] + lam * np.abs(t["L_F"] - pre["LF_pre"]); ax[1].plot(k, J, label=f"J lam={lam}"); ax[1].axvline(k[J.argmin()], ls=":", c="gray")
ax[1].set_yscale("log"); ax[1].legend(); ax[2].plot(k, t["A_T"], label="A_T"); ax[2].plot(k, t["A_F"], label="A_F"); ax[2].legend()
for a in ax: a.set_xlabel("step")
plt.tight_layout(); plt.show()
""")

md("""## 10. Tune tham số của luật J bằng Optuna (λ, q)
λ (của J-argmin và J-online) và q (của J-online) là tham số của luật dừng nên được phép chỉnh. Cell này chỉ đọc `traj_*.npz`, `premise.json`, `oracle_mu.npy`, `oracle_refs.npz` đã lưu: chạy trên CPU, vài phút, không unlearn lại.

- Mục tiêu: điểm dừng có **các chỉ số gần retrain** (gap của L_R, L_F, L_V, A_R, A_F, A_V và d_F/ν). Điểm của một snapshot = trung bình thứ hạng phần trăm của nó trong chính quỹ đạo đó (0 = tốt nhất), nên không phụ thuộc thang đo. **L_T, A_T và các chỉ số MIA/RMIA (dùng tập test) không nằm trong mục tiêu**, chỉ được báo cáo để đo độc lập, vì T giống nhau ở mọi seed nên leave-one-seed-out không bảo vệ được nó.
- Bảng kết quả có thêm cột `mia_eff`, `loss_auc`, `rmia_auc`, `rmia_tpr` (gap tới retrain) cho mọi luật. Dòng `none` là **mô hình trước khi unlearn** (epoch 0), để thấy mỗi luật unlearn được đến đâu.
- **Leave-one-seed-out**: tham số tune trên các seed còn lại rồi áp lên seed bị giữ ra, nên số báo cáo không bị fit vào chính seed đang đo.
- Kết quả: `tune_results.md`, `tune_results.csv`, `tune_params.json` (λ, q tune trên cả 3 seed, dùng lại ở mục 11).""")
code("""
# oracle_refs.npz (loss từng mẫu của các mô hình retrain, dùng để tính RMIA offline) là file mới: chạy lại stage train.
# Các checkpoint .pt đã có nên bước này chỉ nạp lại model, vài phút.
procs = launch("train", "refs")
for p in procs: p.wait()
""")
code("""
!python mu_experiment.py --preset full --out /kaggle/working/runs/full --stage tune --seeds 0 1 2 --tune_trials 100
""")
code("""
from IPython.display import Markdown
Markdown(open(f"{OUT}/tune_results.md", encoding="utf-8").read())
""")

md("""## 11. Unlearn tiếp tới khi gần retrain nhất: epoch nào?
Với mỗi (phương pháp, lr), cell này **tiếp tục unlearn vượt trần 300 epoch** cho tới khi mô hình gần retrain thật nhất có thể, rồi ghi **epoch đạt cực tiểu gap**, và so với epoch mà J-argmin và J-online chọn để đo hai điểm cách nhau bao nhiêu epoch.

- Chạy tiếp từ θ0 với cùng seed và lr đã chọn (Optuna), có eval và lưu snapshot mỗi 10 bước. Dừng khi cả d_F/ν (làm mượt 3 điểm) lẫn gap trung bình A_F, A_R, A_V không cải thiện trong `--patience` snapshot liên tiếp (mặc định 30 = 7,5 epoch), hoặc khi chạm `--toretrain_max_epochs` (mặc định 1000). **Tập test không dùng để dừng.**
- Quỹ đạo lưu ở `traj_<method>_toretrain.npz`. Cột "at end" cho biết seed nào chưa đạt cực tiểu (cực tiểu nằm ở cuối quỹ đạo, nên epoch thật còn lớn hơn).
- Báo cáo có thêm **bảng theo từng chỉ số** (L_R, L_F, L_V, L_T, A_R, A_F, A_V, A_T, MIA-eff, loss-MIA AUC, RMIA AUC, RMIA TPR): gap **trước unlearn** (epoch 0), epoch mà chính chỉ số đó gần retrain nhất, gap tại đó, và gap tại epoch J-argmin dùng λ tune (đọc từ `tune_params.json`, hoặc đặt tay bằng `--lam ga=0.074 ft=0.359`).
- Muốn thử lr khác, thêm `--lr_mults 0.3 1 3` (lr = lr Optuna × hệ số).
- Cái này **dùng retrain nên chỉ là chẩn đoán/cận trên**, không phải luật dừng. Báo cáo: `toretrain_results.md/csv`.""")
code("""
procs = launch("toretrain", "toretrain", extra="--lr_mults 1")
for p in procs: p.wait()
!tail -n 8 /kaggle/working/runs/full/log_gpu0.txt; echo ------; tail -n 8 /kaggle/working/runs/full/log_gpu1.txt
""")
code("""
!python mu_experiment.py --preset full --out /kaggle/working/runs/full --stage toretrain_report --seeds 0 1 2 --lr_mults 1
from IPython.display import Markdown
Markdown(open(f"{OUT}/toretrain_results.md", encoding="utf-8").read())
""")

md("""## 11b. Thử lr khác cho ga, salun, ft
Trong lần chạy (12), ở epoch 25 (K100) ga và salun vẫn chưa quên gì (A_F gap 6,37 như trước unlearn), nhưng tới epoch 75 (K300) đã lệch A_R 2,9 (ga) và 1,7 (salun). Nghĩa là quỹ đạo đi từ "chưa đổi" sang "đã hỏng R" trong chừng 50 epoch, nên J có rất ít điểm ở giữa để chọn. lr hiện là lr **lớn nhất** thỏa L_V sau 200 bước ≤ 1.2·L_V(0), tức sát mép chịu được.
- **ga, salun:** lr × 0.3 và × 0.1, để đoạn chuyển tiếp dài ra và có nhiều snapshot hơn. `--patience 60` (60 snapshot = 150 epoch, gấp đôi mặc định) để không dừng sớm khi đoạn gần như phẳng dài thêm.
- **ft:** lr × 1.5 và × 2.
- Dùng cơ chế `--lr_mults` của bước toretrain: quỹ đạo lưu ở `traj_<method>_toretrain_x<hệ số>.npz`, **không ghi đè** kết quả hệ số 1.
- Báo cáo đặt λ = 1 (`--lam`), in epoch J-argmin so với epoch gần retrain nhất cho từng lr.
Chạy trên GPU, vài chục phút.""")
code("""
procs = launch("toretrain", "toretrain_lr_a", extra="--methods ga salun --lr_mults 0.3 0.1 --patience 60")
for p in procs: p.wait()
procs = launch("toretrain", "toretrain_lr_b", extra="--methods ft --lr_mults 1.5 2")
for p in procs: p.wait()
!tail -n 12 /kaggle/working/runs/full/log_gpu0.txt; echo ------; tail -n 12 /kaggle/working/runs/full/log_gpu1.txt
""")
code("""
!python mu_experiment.py --preset full --out /kaggle/working/runs/full --stage toretrain_report --seeds 0 1 2 --methods ga salun ft --lr_mults 1 0.3 0.1 1.5 2 --lam ga=1 salun=1 ft=1
from IPython.display import Markdown
Markdown(open(f"{OUT}/toretrain_results.md", encoding="utf-8").read())
""")


md("## 12. Nén kết quả để tải về\nTạo `/kaggle/working/results_bundle.zip` gồm `results.md`, `results_all.csv`, `tune_results.md/csv`, `toretrain_results.md/csv`, `gap_vs_step.png`, các `premise.json`, `results_*.json`, `traj_*.npz`, `oracle_mu.npy` và log (bỏ qua file checkpoint `.pt` cho nhẹ). Bấm **Save Version** để file nằm trong tab Output.")
code("""
import zipfile
with zipfile.ZipFile("/kaggle/working/results_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT):
        for f in files:
            if f.endswith(".pt"):
                continue
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, OUT))
print("size MB:", round(os.path.getsize("/kaggle/working/results_bundle.zip") / 1e6, 2))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle_notebook.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote kaggle_notebook.ipynb")
