# 真实 vLLM 的 A1 aten 多算子框架级验证编排。
#
# 做什么:
#   1. 生成/复用一个小模型（FLAGOS_MODEL_PATH 优先，否则临时生成 tiny Llama）。
#   2. 基线跑一次真实 vLLM 前向（无注入）。
#   3. 注入跑一次（sitecustomize 在每个 vLLM 子进程内注册本仓库的 9 个
#      A1 aten 算子）。
#   4. 断言: 输出逐位一致；且至少一个被注入算子被真实前向消费（计数 > 0）。
#
# 这是「第 4 步 应用层」的落地: 先前的 ops/<op>/test/framework_level.py
# 用等价 torch API 子进程模拟，这里换成真实 vLLM。
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
INJECTION = ROOT / "injection"

# 算子 → 计数文件环境变量（与 ops/<op>/register.py 一致）
COUNT_ENV = {
    "type_as": "A1_TYPE_AS_COUNT_FILE",
    "clone": "A1_CLONE_COUNT_FILE",
    "contiguous": "A1_CONTIGUOUS_COUNT_FILE",
    "copy_": "A1_COPY_COUNT_FILE",
    "dropout": "A1_DROPOUT_COUNT_FILE",
    "empty_like": "A1_EMPTY_LIKE_COUNT_FILE",
    "empty_strided": "A1_EMPTY_STRIDED_COUNT_FILE",
    "item": "A1_ITEM_COUNT_FILE",
    "_local_scalar_dense": "A1_LSD_COUNT_FILE",
    "embedding": "A1_EMBEDDING_COUNT_FILE",
    "sdpa_math": "A1_SDPA_MATH_COUNT_FILE",
    "linear": "A1_LINEAR_COUNT_FILE",
    "layer_norm": "A1_LAYER_NORM_COUNT_FILE",
    "native_layer_norm": "A1_NATIVE_LAYER_NORM_COUNT_FILE",
    "matmul": "A1_MATMUL_COUNT_FILE",
    "gelu": "A1_GELU_COUNT_FILE",
    "softmax": "A1_SOFTMAX_COUNT_FILE",
    "_softmax": "A1_SOFTMAX_PRIVATE_COUNT_FILE",
}


def vllm_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("vllm") is not None


def ensure_model() -> str:
    """返回可用模型路径。FLAGOS_MODEL_PATH 优先，否则生成 tiny Llama。"""
    env = os.environ.get("FLAGOS_MODEL_PATH")
    if env and Path(env, "config.json").is_file():
        return env
    d = Path(tempfile.gettempdir()) / "flagos_tiny_llama"
    if (d / "config.json").is_file():
        return str(d)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (LlamaConfig, LlamaForCausalLM,
                              PreTrainedTokenizerFast)

    words = ["<unk>", "<s>", "</s>", "<pad>", "the", "future", "of", "AI",
             "is", "bright", "hello", "world", "a", "b", "c", "1", "2", "3",
             "machine", "learning", "model", "data", "test", "prompt"]
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>",
                            eos_token="</s>", unk_token="<unk>",
                            pad_token="<pad>").save_pretrained(str(d))
    cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=64,
                      intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4,
                      max_position_embeddings=256, bos_token_id=1,
                      eos_token_id=2, pad_token_id=3)
    import torch
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(str(d))
    return str(d)


def _run(model: str, out_json: str, *, inject: bool, count_dir: str,
         dispatch_key: str, extra_env: dict | None = None) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(INJECTION), str(ROOT), env.get("PYTHONPATH", "")])
    env["VLLM_LOGGING_LEVEL"] = "WARNING"
    if inject:
        env["FLAGOS_A1_ATEN_INJECT"] = "1"
        env["FLAGOS_TEMPLATES_ROOT"] = str(ROOT)
        env["A1_DISPATCH_KEY"] = dispatch_key
        env["FLAGOS_C2_COUNT_DIR"] = count_dir
        for op, var in COUNT_ENV.items():
            env[var] = str(Path(count_dir) / op)
        for k, v in (extra_env or {}).items():
            env[k] = v
    cmd = [sys.executable, str(HERE / "_aten_runner.py"), str(out_json), model]
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT))
    return json.loads(Path(out_json).read_text())


def _agg_counts(count_dir: str) -> dict:
    """聚合计数文件为 {算子: 命中数}。

    两类文件来源（同一命中可能双写——模块级 ``op.pid`` 与 C2 counter
    ``op_hits.pid.json``）: 同算子两类并存时**以 C2 counter 为准**
    （带 run_id/阶段 hit_times, 是 harness 的权威口径; 相加会重复计数
    —— 2026-11-28 实证: ``_softmax_hits_*.json`` 曾因 .json 后缀未剥
    而整文件名入库, 且与模块级文件双计）。
    """
    counter: dict[str, int] = {}
    module: dict[str, int] = {}
    for p in glob.glob(str(Path(count_dir) / "*")):
        op = os.path.basename(p)
        if op.endswith(".json"):
            op = op[:-len(".json")]
        stem, dot, tail = op.rpartition(".")
        if dot and tail.isdigit():      # 计数文件带 pid 后缀 → 还原算子名
            op = stem
        match = re.match(r"(.+)_hits_\d+$", op)
        if match:
            op = match.group(1)
            target = counter
        else:
            target = module
        try:
            data = json.load(open(p))
            if isinstance(data, dict) and "hits" in data:
                value = data["hits"]
                value = value if isinstance(value, (int, float)) else 0
            else:
                value = sum(
                    item for item in data.values()
                    if isinstance(item, (int, float))
                    and not isinstance(item, bool)
                )
            target[op] = target.get(op, 0) + value
        except (OSError, ValueError):
            continue
    # counter 文件优先, 其未覆盖的算子回退模块级文件
    agg = dict(module)
    agg.update(counter)
    return agg


def run_real_vllm(profile) -> dict:
    model = ensure_model()
    dispatch_key = os.environ.get("A1_DISPATCH_KEY", profile.dispatch_key)
    probe_ops = os.environ.get("A1_ENGINE_PROBE_OPS", "")
    with tempfile.TemporaryDirectory() as d:
        out_base = os.path.join(d, "base.json")
        out_inj = os.path.join(d, "inj.json")
        count_dir = os.path.join(d, "counts")
        os.makedirs(count_dir, exist_ok=True)
        extra_env = {}
        if probe_ops:
            # 引擎内定向消费探针: baseline/injected 同输入双跑, 输出由
            # 本函数逐位对照（覆盖引擎前向不自然消费的算子, 如 matmul）。
            extra_env["A1_ENGINE_PROBE_OPS"] = probe_ops
            extra_env["A1_PROBE_DEVICE"] = os.environ.get(
                "A1_PROBE_DEVICE", "cuda:0")
        if profile.name.startswith("p800"):
            # P800 上 sdpa_math 走 vendor O/LSE + exact-P 实现（与 op 层交付一致）
            extra_env["A1_SDPA_MATH_IMPL"] = "p800"
            ops = [o.strip() for o in
                   os.environ.get("FLAGOS_A1_OPS", "").split(",") if o.strip()]
            if "sdpa_math" in ops:
                # 真实引擎等价消费者: prefill 注意力 → A1 private math；
                # 证据 = 命中计数 + 概率图统计 JSONL + 梯度 probe。
                extra_env["A1_SDPA_CONSUMER"] = "prefill"
                extra_env["A1_SDPA_EVIDENCE_FILE"] = os.path.join(
                    count_dir, "sdpa_evidence.jsonl")
                extra_env["A1_SDPA_GRADPROBE"] = "1"
        base = _run(model, out_base, inject=False, count_dir=count_dir,
                    dispatch_key=dispatch_key)
        inj = _run(model, out_inj, inject=True, count_dir=count_dir,
                    dispatch_key=dispatch_key, extra_env=extra_env)
        counts = _agg_counts(count_dir)
        sdpa = _agg_sdpa_evidence(count_dir, inj)
        # 原始命中记录（按 PID 拆分, 含 hit_times——评审 2026-11-30:
        # 生成/探针窗口分开归因; 原始记录随证据归档）
        hit_records = []
        for p in sorted(glob.glob(str(Path(count_dir) / "*_hits_*.json"))):
            try:
                rec = json.loads(Path(p).read_text())
                hit_records.append({
                    "op": rec.get("op"),
                    "pid": rec.get("pid"),
                    "ppid": rec.get("ppid"),
                    "hits": rec.get("hits"),
                    "hit_times": rec.get("hit_times"),
                })
            except (OSError, ValueError):
                continue

    match = base["output_token_ids"] == inj["output_token_ids"]
    probe = None
    if probe_ops:
        probe_base = base.get("probe") or {}
        probe_inj = inj.get("probe") or {}
        probe = {
            "ops": [x.strip() for x in probe_ops.split(",") if x.strip()],
            "bitwise_match": {
                k: (isinstance(probe_base.get(k), list)
                    and probe_base.get(k) == probe_inj.get(k))
                for k in probe_base
            },
            "baseline": probe_base,
            "injected": probe_inj,
        }
        probe["all_match"] = all(probe["bitwise_match"].values())
    total = sum(v for k, v in counts.items() if "." not in k
                and not k.count("_hits_"))
    return {
        "ok": bool(match and total > 0),
        "engine": "vllm",
        "profile": profile.name,
        "model": model,
        "output_match": match,
        "counts": counts,
        "total_calls": total,
        "probe": probe,
        # 双跑原始 token（评审 2026-11-30: 原始 token 随证据归档）
        "tokens": {"baseline": base.get("output_token_ids"),
                   "injected": inj.get("output_token_ids")},
        # 生成窗口 + runner pid + 按 PID 拆分的原始命中记录
        "generate_window": inj.get("generate_window"),
        "runner_pid": inj.get("runner_pid"),
        "hit_records": hit_records,
        "sdpa": sdpa,
        "latency_s": {"base": base.get("latency_s"),
                      "inj": inj.get("latency_s")},
    }


def _agg_sdpa_evidence(count_dir: str, inj: dict) -> dict:
    """汇 sdpa_math 消费/概率图证据 + 注入运行的梯度 probe 结果。"""
    path = Path(count_dir) / "sdpa_evidence.jsonl"
    sdpa: dict = {}
    if path.is_file():
        import json as _json
        recs = []
        for line in path.read_text().splitlines():
            try:
                recs.append(_json.loads(line))
            except ValueError:
                continue
        consumed = [r for r in recs if r.get("type") == "consume"]
        fallbacks = [r for r in recs if r.get("type") == "fallback"]
        sdpa["consumer"] = "vllm_prefill_attention"
        sdpa["calls"] = len(consumed)
        sdpa["fallbacks"] = len(fallbacks)
        sdpa["fallback_reasons"] = sorted(
            {r.get("reason", "?") for r in fallbacks})
        if consumed:
            sdpa["prob_sample"] = consumed[0]
    if isinstance(inj.get("sdpa_grad"), dict):
        sdpa["grad"] = inj["sdpa_grad"]
    return sdpa
