#!/usr/bin/env python3
"""Fig. 6 (anchor) measured-anchor sweep: directly measures KV recomputation vs. DRAM-tier
fetch on local models.

Per model: start a vLLM+LMCache server (GPU prefix cache off) -> run 6.4K-token cold/hit
requests, 3 reps each (TTFT + nvidia-smi power sampling) -> shut down. Output:
RAW/fig6_anchors/anchors.csv

Energy: E = (measured mean power - idle power) x latency [GPU board level, nvidia-smi 100ms
samples]

Live launcher: starts a vLLM server and loads models. The MODELS list requests only 0.5B and
14B. Loading larger models needs a host with more memory than the test machine had.

Usage (only when a human actually wants to run this, outside this task): run_fig6_anchor_sweep.py
"""
from __future__ import annotations

import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW, SERVING_PYTHON  # noqa: E402

OUT = RAW / "fig6_anchors"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    # (name, gpu_util, max_len)
    ("Qwen/Qwen2.5-0.5B-Instruct", 0.3, 16384),
    ("Qwen/Qwen3-14B", 0.55, 16384),
]

LMCFG = OUT / "lmcache_cpu.yaml"
LMCFG.write_text("chunk_size: 256\nlocal_cpu: true\nmax_local_cpu_size: 40\nenable_blending: false\n")


class PowerSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples: list[float] = []
        self.stop_flag = False

    def run(self):
        while not self.stop_flag:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip()
                self.samples.append(float(out.splitlines()[0]))
            except Exception:
                pass
            time.sleep(0.1)


def request_once(model: str, prompt: str) -> tuple[float, int]:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0.0, "max_tokens": 1}
    req = urllib.request.Request(
        "http://127.0.0.1:8200/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as h:
        body = json.loads(h.read())
    return time.perf_counter() - t0, int(body["usage"]["prompt_tokens"])


def measure_energy(model: str, prompt: str, repeats: int) -> tuple[list[float], float]:
    """Per-repeat request latencies, and the mean GPU power (W) during the requests."""
    sampler = PowerSampler()
    sampler.start()
    lats = []
    for _ in range(repeats):
        dt, _ = request_once(model, prompt)
        lats.append(dt)
    sampler.stop_flag = True
    sampler.join(timeout=2)
    return lats, statistics.mean(sampler.samples) if sampler.samples else 0.0


def idle_power(seconds: float = 4.0) -> float:
    sampler = PowerSampler()
    sampler.start()
    time.sleep(seconds)
    sampler.stop_flag = True
    sampler.join(timeout=2)
    return statistics.mean(sampler.samples) if sampler.samples else 0.0


def wait_server(model: str, log: Path, timeout_s: int = 1200) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8200/v1/models", timeout=3) as h:
                if model in h.read().decode():
                    return True
        except Exception:
            pass
        if log.exists() and "EngineCore failed" in log.read_text(errors="ignore"):
            return False
        time.sleep(10)
    return False


def main() -> None:
    rows = []
    for model, util, max_len in MODELS:
        tag = model.split("/")[-1]
        log = OUT / f"vllm_{tag}.log"
        env = dict(os.environ)
        env["PATH"] = f"{Path(SERVING_PYTHON).parent}:" + env.get("PATH", "")
        env["LMCACHE_CONFIG_FILE"] = str(LMCFG)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        print(f"=== {tag}: launching server ===", flush=True)
        proc = subprocess.Popen(
            [SERVING_PYTHON, "-m", "vllm.entrypoints.openai.api_server",
             "--model", model, "--served-model-name", model,
             "--host", "127.0.0.1", "--port", "8200",
             "--max-model-len", str(max_len),
             "--gpu-memory-utilization", str(util),
             "--no-enable-prefix-caching",
             "--kv-transfer-config", '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'],
            stdout=log.open("w"), stderr=subprocess.STDOUT, env=env,
            preexec_fn=os.setsid,
        )
        try:
            if not wait_server(model, log):
                print(f"  {tag}: server failed (see {log})", flush=True)
                continue
            # one warmup request (JIT/graph capture etc.)
            request_once(model, f"[warmup {uuid.uuid4().hex}] hello")
            p_idle = idle_power()
            prompt = f"[{uuid.uuid4().hex}] " + "object " * 6400 + " Reply OK."
            # cold: fresh content every time (uuid salt) -> full prefill
            cold_lats, cold_p = [], []
            for _ in range(3):
                pr = f"[{uuid.uuid4().hex}] " + "object " * 6400 + " Reply OK."
                lats, p = measure_energy(model, pr, 1)
                cold_lats += lats
                cold_p.append(p)
            # one store request + 3 hit requests
            request_once(model, prompt)
            time.sleep(1.0)
            hit_lats, hit_p = measure_energy(model, prompt, 3)
            # KV size / retrieve throughput from the LMCache log
            text = log.read_text(errors="ignore")
            import re
            kv_gb = 0.0
            ret_gbps = []
            for m in re.finditer(r"Retrieved (\d+) out of \d+ required tokens.*?size: ([0-9.]+) gb, cost ([0-9.]+) ms, throughput: ([0-9.]+) GB/s", text):
                if int(m.group(1)) >= 6000:
                    kv_gb = float(m.group(2))
                    ret_gbps.append(float(m.group(4)))
            cold_med = statistics.median(cold_lats)
            hit_med = statistics.median(hit_lats)
            row = {
                "model": tag,
                "prompt_tokens": 6446,
                "cold_ttft_ms": round(cold_med * 1000, 1),
                "hit_ttft_ms": round(hit_med * 1000, 1),
                "ttft_speedup": round(cold_med / hit_med, 2),
                "kv_gb_6k4": kv_gb,
                "retrieve_gbps": round(statistics.median(ret_gbps), 1) if ret_gbps else None,
                "gpu_idle_w": round(p_idle, 0),
                "gpu_power_cold_w": round(statistics.mean(cold_p), 0),
                "gpu_power_hit_w": round(hit_p, 0),
                "energy_cold_j": round((statistics.mean(cold_p) - p_idle) * cold_med, 2),
                "energy_hit_j": round((hit_p - p_idle) * hit_med, 2),
            }
            rows.append(row)
            print("  ", row, flush=True)
        finally:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            time.sleep(8)
    with (OUT / "anchors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", OUT / "anchors.csv")


if __name__ == "__main__":
    main()
