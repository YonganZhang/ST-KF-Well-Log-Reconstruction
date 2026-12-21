"""简单 GPU 队列：每行一个训练命令参数，分配到空闲 GPU（每卡同时 N 个任务），日志写 runs/_logs/。

用法: .venv/bin/python scripts/run_queue.py jobs.txt --gpus 2,4,5,6 --per-gpu 2
jobs.txt 每行例如: --model bigru --seed 0
"""
import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("jobs"); ap.add_argument("--gpus", required=True); ap.add_argument("--per-gpu", type=int, default=2)
ap.add_argument("--stagger", type=float, default=0.0, help="相邻两次启动的最小间隔秒数（错开数据加载的内存峰值）")
a = ap.parse_args()
jobs = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith("#")]


def _tag(j):
    t = j.split()
    return t[t.index("--tag") + 1] if "--tag" in t else None


# 可续跑：已有 meta.json 的运行跳过
jobs = [j for j in jobs if not (_tag(j) and (ROOT / "runs" / _tag(j) / "meta.json").exists())]
print("pending", len(jobs), flush=True)
slots = [g for g in a.gpus.split(",") for _ in range(a.per_gpu)]
logs = ROOT / "runs" / "_logs"; logs.mkdir(parents=True, exist_ok=True)
running = {}
last_start = 0.0
while jobs or running:
    for s, (p, j) in list(running.items()):
        if p.poll() is not None:
            print(time.strftime("%H:%M:%S"), "done rc=%d" % p.returncode, j, flush=True); del running[s]
    for i, g in enumerate(slots):
        if i not in running and jobs and time.time() - last_start >= a.stagger:
            j = jobs.pop(0)
            name = _tag(j) or j.replace("--", "").replace(" ", "_").replace("=", "")[:200]
            if j.startswith("lgbm"):
                cmd = [sys.executable, str(ROOT / "scripts/train_lgbm.py")] + j.split()[1:]
            else:
                cmd = [sys.executable, str(ROOT / "scripts/train.py")] + j.split()
            env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": g}
            p = subprocess.Popen(cmd, stdout=open(logs / f"{name}.log", "w"), stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            running[i] = (p, j); last_start = time.time(); print(time.strftime("%H:%M:%S"), "start gpu", g, j, flush=True)
    time.sleep(10)
print("ALL DONE", flush=True)
