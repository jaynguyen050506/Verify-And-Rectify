"""
VAR: Matcher + VAR evaluation launcher.

Usage (from VAR root):
    # Single benchmark
    python scripts/launch_matcher_var.py --benchmarks coco

    # Multiple benchmarks
    python scripts/launch_matcher_var.py --benchmarks fss coco lvis

    # All five paper benchmarks (default)
    python scripts/launch_matcher_var.py

    # Specify GPUs and seeds
    python scripts/launch_matcher_var.py --benchmarks coco --gpus 0,1,2,3 --seeds 42
"""

import argparse
import os
import subprocess
import sys
import time
from threading import Lock, Thread

REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCHER_DIR = os.path.join(REPO_ROOT, "Matcher")
DEFAULT_BENCHMARKS = ['fss', 'coco', 'lvis', 'paco_part', 'pascal_part']

# Pre-defined per-benchmark settings matching the VAR paper:
# Semantic: eta=1e-3, num_centers=8, neg_points=4
# Part:     eta=1e-4, num_centers=5, neg_points=3
BENCHMARK_CONFIGS = {
    'coco':        {'eta': 0.001,  'nshots': [1, 5], 'folds': [0, 1, 2, 3],   'alpha': 1.0, 'beta': 0.0, 'exp': 0.0, 'merging': 9,  'num_centers': 8, 'neg_points': 4},
    'fss':         {'eta': 0.001,  'nshots': [1, 5], 'folds': [0],            'alpha': 0.8, 'beta': 0.2, 'exp': 1.0, 'merging': 10, 'num_centers': 8, 'neg_points': 4},
    'lvis':        {'eta': 0.001,  'nshots': [1, 5], 'folds': list(range(10)),'alpha': 1.0, 'beta': 0.0, 'exp': 0.0, 'merging': 9,  'num_centers': 8, 'neg_points': 4},
    'paco_part':   {'eta': 0.0001, 'nshots': [1, 5], 'folds': [0, 1, 2, 3],   'alpha': 0.5, 'beta': 0.5, 'exp': 0.0, 'merging': 5,  'num_centers': 5, 'neg_points': 3},
    'pascal_part': {'eta': 0.0001, 'nshots': [1, 5], 'folds': [0, 1, 2, 3],   'alpha': 0.5, 'beta': 0.5, 'exp': 0.0, 'merging': 5,  'num_centers': 5, 'neg_points': 3},
    'dis':         {'eta': 0.0001, 'nshots': [1],    'folds': [0],            'alpha': 0.8, 'beta': 0.2, 'exp': 1.0, 'merging': 10, 'num_centers': 5, 'neg_points': 3},
}


def build_tasks(benchmarks, seeds, nshots_override=None):
    tasks = []
    for bm in benchmarks:
        cfg = BENCHMARK_CONFIGS[bm]
        nshots = nshots_override if nshots_override else cfg['nshots']
        for fold in cfg['folds']:
            for nshot in nshots:
                for seed in seeds:
                    tasks.append({**cfg, 'benchmark': bm, 'fold': fold,
                                  'nshot': nshot, 'seed': seed})
    return tasks


def run_experiment(task, gpu_id):
    bm, fold, nshot, seed = task['benchmark'], task['fold'], task['nshot'], task['seed']
    log_dir = os.path.join(REPO_ROOT, "results", "matcher_var", bm)
    os.makedirs(log_dir, exist_ok=True)

    cmd = [
        sys.executable, "var_for_matcher.py",
        "--benchmark",             bm,
        "--nshot",                 str(nshot),
        "--fold",                  str(fold),
        "--seed",                  str(seed),
        "--eta",                   str(task['eta']),
        "--gamma",                 "0.1",
        "--alpha",                 str(task['alpha']),
        "--beta",                  str(task['beta']),
        "--exp",                   str(task['exp']),
        "--num_merging_mask",      str(task['merging']),
        "--num_centers",           str(task['num_centers']),
        "--num_neg_prompts",       str(task['neg_points']),
        "--max_sample_iterations", "30",
        "--nested",                "6",
        "--repair_mode",           "audit_full",
        "--bg_quantile",           "0.20",
        "--alpha_list",            "0.0",
        "--beta_list",             "0.0",
        "--use_score_filter",
        "--box_nms_thresh",        "0.65",
        "--sample-range",          "(4,6)",
        "--multimask_output",      "0",
        "--log-root",              os.path.join(log_dir, f"f{fold}_n{nshot}_s{seed}"),
    ]

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    print(f"[GPU {gpu_id}] Start : matcher-var  {bm}  fold={fold}  nshot={nshot}  seed={seed}")
    with open(os.path.join(log_dir, f"f{fold}_n{nshot}_s{seed}.out"), "w") as f:
        subprocess.run(cmd, env=env, cwd=MATCHER_DIR, stdout=f, stderr=subprocess.STDOUT)
    print(f"[GPU {gpu_id}] Done  : matcher-var  {bm}  fold={fold}  nshot={nshot}  seed={seed}")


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
    parser = argparse.ArgumentParser(description="VAR: Matcher evaluation launcher")
    parser.add_argument("--benchmarks", nargs="+",
                        choices=list(BENCHMARK_CONFIGS), default=DEFAULT_BENCHMARKS,
                        help="Benchmarks to evaluate (default: fss coco lvis paco_part pascal_part)")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5",
                        help="Comma-separated GPU IDs")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46",
                        help="Comma-separated random seeds (default: 42,43,44,45,46)")
    parser.add_argument("--nshots", type=str, default="",
                        help="Optional comma-separated shot counts to override defaults (e.g. 1 or 1,5)")
    args = parser.parse_args()

    gpus   = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    seeds  = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    nshots = [int(n.strip()) for n in args.nshots.split(",") if n.strip()] if args.nshots else None
    lock   = Lock()
    queue  = build_tasks(args.benchmarks, seeds, nshots_override=nshots)
    print(f"Benchmarks : {args.benchmarks}")
    print(f"Seeds      : {seeds}")
    print(f"Total tasks: {len(queue)}  |  GPUs: {gpus}")

    threads = [Thread(target=worker, args=(g, queue, lock), daemon=True) for g in gpus]
    for t in threads:
        t.start()
        time.sleep(1)

    for t in threads:
        try:
            while t.is_alive():
                t.join(timeout=1.0)
        except KeyboardInterrupt:
            print("\nStopped.")
            sys.exit(1)

    print("All Matcher-VAR experiments completed.")
