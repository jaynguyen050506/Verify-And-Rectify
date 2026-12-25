"""
VAR: PerSAM-F + VAR evaluation launcher.

Usage (from VAR root):
    # Single benchmark
    python scripts/launch_persam_var.py --benchmarks coco

    # Multiple benchmarks
    python scripts/launch_persam_var.py --benchmarks fss coco lvis

    # All five paper benchmarks (default)
    python scripts/launch_persam_var.py

    # Specify GPUs and seeds
    python scripts/launch_persam_var.py --benchmarks coco --gpus 0,1,2,3 --seeds 42
"""

import argparse
import os
import subprocess
import sys
import time
from threading import Lock, Thread

REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERSAM_DIR = os.path.join(REPO_ROOT, "Personalize-SAM")
DEFAULT_BENCHMARKS = ['fss', 'coco', 'lvis', 'paco_part', 'pascal_part']

# Pre-defined per-benchmark settings matching the VAR paper:
# Semantic: eta=1e-3, points=5, neg_points=4
# Part:     eta=1e-4, points=3, neg_points=3
BENCHMARK_CONFIGS = {
    'coco':        {'eta': '1e-3', 'points': 5, 'neg_points': 4, 'folds': [0, 1, 2, 3]},
    'fss':         {'eta': '1e-3', 'points': 5, 'neg_points': 4, 'folds': [0]},
    'lvis':        {'eta': '1e-3', 'points': 5, 'neg_points': 4, 'folds': list(range(10))},
    'paco_part':   {'eta': '1e-4', 'points': 3, 'neg_points': 3, 'folds': [0, 1, 2, 3]},
    'pascal_part': {'eta': '1e-4', 'points': 3, 'neg_points': 3, 'folds': [0, 1, 2, 3]},
    'dis':         {'eta': '1e-4', 'points': 3, 'neg_points': 3, 'folds': [0]},
}


def build_tasks(benchmarks, seeds):
    tasks = []
    for bm in benchmarks:
        cfg = BENCHMARK_CONFIGS[bm]
        for fold in cfg['folds']:
            for seed in seeds:
                tasks.append({**cfg, 'benchmark': bm, 'fold': fold, 'seed': seed})
    return tasks


def run_experiment(task, gpu_id):
    bm, fold, seed = task['benchmark'], task['fold'], task['seed']
    out_dir = os.path.join(REPO_ROOT, "results", "persam_var", bm)
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        sys.executable, "var_for_persam.py",
        "--benchmark",       bm,
        "--fold",            str(fold),
        "--seed",            str(seed),
        "--eta",             task['eta'],
        "--gamma",           "1e-1",
        "--points_num",      str(task['points']),
        "--num_neg_prompts", str(task['neg_points']),
        "--nested",          "6",
        "--repair_mode",     "audit_full",
        "--bg_quantile",     "0.20",
        "--alpha_list",      "0.0",
        "--beta_list",       "0.0",
        "--log-root",        os.path.join(out_dir, f"f{fold}_s{seed}"),
    ]

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    print(f"[GPU {gpu_id}] Start : persam-var  {bm}  fold={fold}  seed={seed}")
    with open(os.path.join(out_dir, f"f{fold}_s{seed}.out"), "w") as f:
        subprocess.run(cmd, env=env, cwd=PERSAM_DIR, stdout=f, stderr=subprocess.STDOUT)
    print(f"[GPU {gpu_id}] Done  : persam-var  {bm}  fold={fold}  seed={seed}")


def worker(gpu_id, queue, lock):
    while True:
        with lock:
            if not queue:
                return
            task = queue.pop(0)
        try:
            run_experiment(task, gpu_id)
        except Exception as e:
            print(f"[GPU {gpu_id}] Error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAR: PerSAM-F evaluation launcher")
    parser.add_argument("--benchmarks", nargs="+",
                        choices=list(BENCHMARK_CONFIGS), default=DEFAULT_BENCHMARKS,
                        help="Benchmarks to evaluate (default: fss coco lvis paco_part pascal_part)")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5",
                        help="Comma-separated GPU IDs")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46",
                        help="Comma-separated random seeds (default: 42,43,44,45,46)")
    args = parser.parse_args()

    gpus  = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    lock  = Lock()
    queue = build_tasks(args.benchmarks, seeds)
    print(f"Benchmarks : {args.benchmarks}")
    print(f"Seeds      : {seeds}")
    print(f"Total tasks: {len(queue)}  |  GPUs: {gpus}")

    threads = [Thread(target=worker, args=(g, queue, lock), daemon=True) for g in gpus]
    for t in threads:
        t.start()
        time.sleep(2)

    for t in threads:
        try:
            while t.is_alive():
                t.join(timeout=1.0)
        except KeyboardInterrupt:
            print("\nStopped.")
            sys.exit(1)

    print("All PerSAM-VAR experiments completed.")
