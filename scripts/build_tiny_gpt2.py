#!/usr/bin/env python3
"""生成 tiny GPT-2 消费模型（七算子 C2 第二 consumer）。

tiny-Llama（中央 harness 默认模型）用 RMSNorm + silu_and_mul, 引擎前向
不自然消费 aten::layer_norm / aten::gelu; tiny GPT-2（nn.LayerNorm +
gelu MLP）补齐这两个入口的引擎自然消费（matmul 引擎无自然消费点, 走
A1_ENGINE_PROBE_OPS 引擎内定向探针, 见 _aten_runner.py）。

用法: python3 scripts/build_tiny_gpt2.py [--out /tmp/flagos_tiny_gpt2]
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/flagos_tiny_gpt2")
    args = ap.parse_args()
    d = Path(args.out)
    if (d / "config.json").is_file():
        print(f"SKIP: {d} 已存在")
        return 0

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (GPT2Config, GPT2LMHeadModel,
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
    cfg = GPT2Config(
        vocab_size=len(vocab), n_embd=64, n_positions=128, n_ctx=128,
        n_layer=2, n_head=4,
        activation_function="gelu",   # 引擎前向消费 aten::gelu
        layer_norm_epsilon=1e-5,
        bos_token_id=1, eos_token_id=2,
    )
    import torch
    torch.manual_seed(20261128)
    model = GPT2LMHeadModel(cfg)
    model = model.to(torch.float16)
    # lm_head 放大: 随机权重 logits 近并列, 厂商后端在注入时序下的
    # 非确定性抖动会翻转并列 argmax（thead-ppu-c2 实测: 同为 baseline
    # 确定性, 注入运行偶发 [8,..]→[16,..] 翻转, 逐算子 bitwise 自检
    # 143/143 全 0 diff——见 ops/*C2 证据 notes）。放大消除并列, 使
    # 双跑 token 对照反映真实数值差异而非并列抖动。
    with torch.no_grad():
        model.lm_head.weight.mul_(50.0)
    model.save_pretrained(str(d), safe_serialization=True)
    print(f"OK: tiny GPT-2 已写入 {d}（activation=gelu, 2 层, hidden 64）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
