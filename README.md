

#Setup

1- Use Python 3 with PyTorch (CUDA), torchvision, numpy and Pillow. Our runs used one RTX 5090 in a conda environment called `flpilot`. Put the scripts in one working folder (we used `~/fl_pilot`) and run everything from there.

2- CIFAR-10 and CIFAR-100 need no manual download. `code/fl_pilot3.py` downloads them with torchvision into `./data` the first time you use `--dataset cifar10` or `--dataset cifar100`.

3- Tiny-ImageNet is downloaded and converted by a script. Run:
   `python3 server_scripts/prep_tiny.py`
   It downloads `tiny-imagenet-200.zip` from https://cs231n.stanford.edu/tiny-imagenet-200.zip into `data/`, extracts it, and writes `data/tiny_imagenet.pt` (64x64 images, 200 classes). If the server has no internet access, download the zip on another computer, put it in `data/`, and run the same command. Use `--dataset tinyimagenet` afterwards.

4- There is no data partition file to download. The Dirichlet label-skew split over 100 clients is created inside the script from `--alpha` and `--seed`.

5- Each run writes `<out>/<tag>.jsonl`, one line per evaluation (every 10 rounds: round, accuracy, time). The accuracy in the paper is the mean of the last 3 evaluations (31 per run), averaged over seeds. The file name does not contain the learning rate, damping, participation or epochs, so use one `--out` folder per setting.

#Quick check without re-running anything

1- `python3 analysis/check_theory.py` checks the algebra of Propositions 1 to 3 and the Corollary numerically on random instances.

2- `python3 analysis/quad.py` runs the synthetic quadratic of the supplemental file (Appendix B).

3- `python3 analysis/summ_final.py "results*"` summarizes result folders (mean and std over seeds of the last-3 average). The summaries from our server are in `server_scripts/summ_final.txt` and `summ_all.txt`.

4- `python3 analysis/mkfigs.py` redraws the plots of the damping sweeps. It contains the plotted numbers directly and does not read result folders.

#Running the experiments

1- FedDCG, the headline method (called "GG" in our logs and job files):
   `python3 code/fl_pilot3.py --method scaffold --plus_gc 1 --sc_where grad --sc_scale 0.3 --lr 0.1 --dataset cifar10 --alpha 0.1 --frac 0.1 --epochs 5 --clients 100 --rounds 300 --seed 0 --out results_main`
   `--sc_scale` is gamma. `--plus_gc 1` turns on GC, including the server-side classifier centralization. `--sc_where grad` applies the correction to the data gradient only.

2- Other methods: change `--method` to `fedavg`, `fft`, `gc`, `fedgh`, `fedprox` (`--mu 0.01`), `fedcm` or `feddyn`. Undamped SCAFFOLD is `--method scaffold` with the default `--sc_scale 1.0`. SC+F adds `--plus_fft 1 --sc_where grad`. The OT variant is `--method scaffold --plus_gc 1 --sc_scale 0.3` (GC on gradient and correction).

3- Learning rates (grid {0.02, 0.05, 0.1, 0.15} on seed 3, alpha 0.1, 10% participation, from `server_scripts/run_lr.sh`):

| Method | CIFAR-10 | CIFAR-100 |
|---|---|---|
| FedAvg, FFT | 0.05 | 0.1 |
| GC | 0.1 | 0.1 |
| SCAFFOLD, undamped | 0.02 (lowest grid value) | 0.15 |
| SC+F, undamped | 0.05 | 0.1 |
| SC+F damped, OT, FedDCG | 0.1 | 0.1 |
| FedProx, FedGH | 0.02 (grid edge) | see `h_jobs.txt` |
| FedCM, FedDyn | chosen by `select_c.py` | chosen by `select_c.py` |

   Tiny-ImageNet and ResNet-18 use the CIFAR-100 rates (`e_tiny.txt`, `e_r18.txt`). Damping is 0.3 everywhere unless a sweep says otherwise.

4- Label skew and participation: `--alpha` in {0.05, 0.1, 0.3, 0.5, 0.6, 100} and `--frac` in {0.02, 0.05, 0.1, 0.2}. Local epochs: `--epochs` in {1, 3, 5, 10}. Number of clients: `--clients` in {20, 50, 100, 200}.

5- Other datasets and models: add `--dataset tinyimagenet` (seeds 0 to 2), or `--model resnet18 --dataset cifar100` (seeds 0 and 1).

6- Damping sweeps: `--sc_scale` in {0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0} with `--epochs` in {1, 3, 5, 10}, seeds 3 and 4.

7- Staleness diagnostic: `--method scaffold --diag_stale 1 --ideal_batch 1000 --sc_scale 0.3` (or 1.0) with `--frac 0.1` (or 0.02).

8- Staleness-aware damping, the negative result of the supplemental file: add `--sc_stale 0.5` or `--sc_stale 1.0`.

9- The exact runs are listed in `server_scripts/`. Each line of a `*_jobs.txt` file is the argument list of one run, for example `python3 code/fl_pilot3.py <line>`. The `run_*.sh` files create or launch these queues:
   `run_lr.sh` (learning-rate grid), `run_p1.sh`, `run_p2.sh` and `jobs_all.txt` (main grids), `gg_jobs.txt`, `gg2_jobs.txt` and `dg_jobs.txt` (FedDCG settings), `b_jobs.txt` and `h_jobs.txt` (FedProx, FedGH), `c_jobs.txt`, `c2_jobs.txt` and `c3_jobs.txt` (FedCM, FedDyn), `p3_jobs.txt` and `p3b_jobs.txt` (damping by participation), `ke_jobs.txt` and `lim_jobs.txt` (damping by local epochs), `st_jobs.txt` (staleness-aware damping), `run_all2.sh` (diagnostics and cost), `run_e.sh` (second diagnostic, Tiny-ImageNet, ResNet-18).

10- Cost: `server_scripts/bench.py` measures seconds per round and peak GPU memory (results in `bench.txt` and `bench_methods.txt`).

#Which script makes which result in the paper

1- Table I, main grid (label skew and participation): the main-grid job files above, then `analysis/summ_final.py`.

2- Table II, local epochs and number of clients: the epoch and client lines of `jobs_all.txt`, `gg2_jobs.txt` and `dg_jobs.txt`.

3- Table III, FedCM and FedDyn: `c_jobs.txt`, `c2_jobs.txt` and `c3_jobs.txt` with `select_c.py`.

4- Table IV, Tiny-ImageNet and ResNet-18: `run_e.sh` (`e_tiny.txt`, `e_r18.txt`).

5- Table V, cost: `bench.py`.

6- Damping figure: `p3_jobs.txt`, `p3b_jobs.txt`, `ke_jobs.txt` and `lim_jobs.txt`, plotted by `analysis/mkfigs.py`.

7- Staleness figure: the staleness diagnostic (item 7 above), summarized by `agg_diag.py` and `agg_diag2.py`.

8- Appendices of the supplemental file: `analysis/check_theory.py` (identities), `analysis/quad.py` (Appendix B), `st_jobs.txt` (Appendix C).

#Notes on names

1- "GG" in logs and job files is FedDCG. "OT" is damped SCAFFOLD with GC on gradient and correction. "SC" is SCAFFOLD and "FA" is FedAvg.

2- `code/fl_pilot3.py` is the final script and a superset of `fl_pilot.py` and `fl_pilot2.py`. Early jobs were run with `fl_pilot.py` and later ones with `fl_pilot2.py` or `fl_pilot3.py`. `patch_v2.py` and `patch_v3.py` created the later versions and are not needed to run anything.

3- Learning rates and damping values were chosen on test accuracy, because there is no validation split. The paper states this as a limitation.

4- `paper/` is the LaTeX project (`main.tex` and `supplement.tex`). It needs `IEEEtran.bst` from a normal TeX installation.

5- Before sharing this folder, check `server_scripts/server_info.txt` for private information (addresses, user names).
