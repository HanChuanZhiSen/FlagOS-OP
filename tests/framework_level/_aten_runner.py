#!/usr/bin/env python3
"""真实 vLLM 前向 runner（供 A1 aten 多算子框架级验证使用）。

用法:
  _aten_runner.py <out.json> <model_path>

在真实 vLLM v1 引擎上跑一次最小生成，输出 output_token_ids。
A1 注入由 injection/sitecustomize.py 在本进程（含 EngineCore 子进程）
启动时完成，故本脚本不显式注册任何算子。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_json")
    ap.add_argument("model")
    args = ap.parse_args()

    import torch  # noqa: F401
    # 先于 vllm 导入绑定后端：MLU 走 torch_mlu，P800/XPU 走 torch_xmlir。
    # Vendor wheels activate CUDA-compatible device stacks. Other devices
    # (including PPU) bind through their installed torch build and must not
    # fail merely because both optional wheels are absent.
    try:
        import torch_mlu  # noqa: F401
    except ImportError:
        try:
            import torch_xmlir  # noqa: F401
        except ImportError:
            pass
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, enforce_eager=True, max_model_len=128,
              tensor_parallel_size=1, gpu_memory_utilization=0.2,
              trust_remote_code=True, disable_log_stats=True)
    import time as _time
    gen_start = _time.time()
    t0 = time.perf_counter()
    outs = llm.generate(
        ["the future of AI is", "hello world"],
        SamplingParams(max_tokens=16, temperature=0.0, detokenize=False),
    )
    gen_end = _time.time()
    latency = time.perf_counter() - t0
    result = {
        "output_token_ids": [list(o.outputs[0].token_ids) for o in outs],
        "latency_s": round(latency, 4),
        # runner 主进程 pid: harness 用它把计数记录分成 runner 探针 vs
        # EngineCore worker 引擎消费（评审 2026-11-30 第 2 点）
        "runner_pid": os.getpid(),
        # 生成窗口（epoch 秒, 主机时钟）: 供 harness 把 hit_times 归因到
        # 生成/探针窗口（评审 2026-11-30 第 2 点——生成与探针命中分开记录）
        "generate_window": [gen_start, gen_end],
    }
    # sdpa_math 框架级梯度证据（仅注入运行；A1 已由 sitecustomize 注册）
    if (os.environ.get("FLAGOS_A1_ATEN_INJECT") == "1"
            and os.environ.get("A1_SDPA_GRADPROBE") == "1"):
        try:
            import a1_aten_ops
            result["sdpa_grad"] = a1_aten_ops.grad_probe()
        except Exception as e:
            result["sdpa_grad"] = {"ok": False, "error": repr(e)}
    # 引擎内定向消费探针（A1_ENGINE_PROBE_OPS=op1,op2）: 引擎前向不自然
    # 消费的算子（如 aten::matmul——vLLM 注意力经后端路由, 线性层走
    # aten::linear）在 EngineCore worker 进程内、以真实激活形态调用,
    # 计数器如实归因（hit_times 可与 generate 窗口区分）; 双跑
    # baseline/injected 各自记录输出, 由 harness 逐位对照。与
    # A1_SDPA_GRADPROBE 同款进程内探针先例。
    probe_ops = os.environ.get("A1_ENGINE_PROBE_OPS", "")
    if probe_ops:
        result["probe"] = _engine_probe(probe_ops)
    Path(args.out_json).write_text(json.dumps(result))


def _engine_probe(probe_ops: str) -> dict:
    """引擎 worker 进程内逐算子定向调用（真实激活形态, 输出落盘待对照）。

    算子集合固定白名单（本批七算子）, 输入 seed 固定——baseline 与
    injected 两跑输入逐位相同, 输出对照由 harness 完成。
    """
    import torch

    dev_name = os.environ.get("A1_PROBE_DEVICE", "cuda:0")
    dev = torch.device(dev_name)
    torch.manual_seed(20261128)
    out: dict[str, list] = {}
    probes = {
        "matmul": lambda: torch.matmul(
            torch.randn(64, 64, device=dev, dtype=torch.float16),
            torch.randn(64, 64, device=dev, dtype=torch.float16)),
        "linear": lambda: torch.nn.functional.linear(
            torch.randn(32, 64, device=dev, dtype=torch.float16),
            torch.randn(64, 64, device=dev, dtype=torch.float16),
            torch.randn(64, device=dev, dtype=torch.float16)),
        "layer_norm": lambda: torch.nn.functional.layer_norm(
            torch.randn(8, 64, device=dev, dtype=torch.float16), [64],
            torch.randn(64, device=dev, dtype=torch.float16),
            torch.randn(64, device=dev, dtype=torch.float16), 1e-5),
        "native_layer_norm": lambda: torch.ops.aten.native_layer_norm(
            torch.randn(8, 64, device=dev, dtype=torch.float16), [64],
            torch.randn(64, device=dev, dtype=torch.float16),
            torch.randn(64, device=dev, dtype=torch.float16), 1e-5)[0],
        "softmax": lambda: torch.nn.functional.softmax(
            torch.randn(16, 64, device=dev, dtype=torch.float16), dim=-1),
        "_softmax": lambda: torch.ops.aten._softmax(
            torch.randn(16, 64, device=dev, dtype=torch.float16), -1, False),
        "gelu": lambda: torch.nn.functional.gelu(
            torch.randn(256, device=dev, dtype=torch.float16)),
    }
    for op in [x.strip() for x in probe_ops.split(",") if x.strip()]:
        fn = probes.get(op)
        if fn is None:
            continue
        try:
            t = fn()
            out[op] = [t.view(-1)[0:64].float().tolist(),
                       float(t.float().sum())]
        except Exception as e:
            out[op] = {"error": repr(e)[:200]}
    return out


if __name__ == "__main__":
    main()
