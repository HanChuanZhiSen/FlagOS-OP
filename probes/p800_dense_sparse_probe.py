#!/usr/bin/env python3
"""昆仑芯 P800 稠密/稀疏组探针（issues #64/#65/#66 前置取证）。

在 P800 上逐项探测（默认 ``cuda:1`` = 容器 ``CUDA_VISIBLE_DEVICES=1,2`` 下的
物理 XPU2; known-issues #5 的物理 XPU1 有 KL_XID 历史, 不作默认卡）:

  - issue #64 六入口的原生 aten 可用性/精度/边界（fp16/bf16/fp32）、
    dispatch key 在 grad/no_grad/inference_mode 下的命中、安装版 FlagGems
    5.0.0 的注册面与三方精度对照
  - issue #65 ``aten::_efficient_attention_forward`` 直调六返回值
    （数学侧 BHSD, 低层调用 BSHD）
  - issue #66 CSR ``_sparse_mm`` / ``torch.sparse.mm`` 原生可用性与执行落点

安全约束（来源: flag-fixes ``fixes/gelu-kunlunxin-pow`` @ cfff6c85 的
``results/history/boundary-base-rerun-attempts-2026-11-12.json``）:

  * 未打补丁的 FlagGems ``pow`` 路径 + 边界样本集曾把设备打到驱动级
    kernel exception, 该记录明确写 ``do NOT re-trigger on the shared
    device``。本探针**不提供**该组合的入口: GELU 边界样本只在原生路径上跑,
    安装版 FlagGems 的 tanh 路径只用中等幅值随机输入取证。确需复核时用
    flag-fixes 自带的 dumper / 比较器, 在隔离节点上执行。
  * 设备上某个 kernel 一旦异常, 该进程之后的所有 launch 都会静默失败并
    返回未初始化内存（P800 实测 ``status=719``）。所以**每项、每个
    FlagGems 用例都独立子进程**, 父进程扫描 stderr 的异常特征并停止。
  * 全程不启用 profiler tracing（历史楔死现场带
    ``XPU_ENABLE_PROFILER_TRACING=1``, 本探针启动时主动清除）。
  * 启动前用 ``xpu-smi`` 核对目标物理卡空闲; 占用时拒绝运行
    （``--allow-busy`` 可覆盖, 但数字不可用于性能结论）。

用法::

  python3 probes/p800_dense_sparse_probe.py --isolated            # 默认项
  python3 probes/p800_dense_sparse_probe.py --item linear_native   # 单项

输出 ``probes/out/p800_dense_sparse_probe.json``（按项合并, 带采集时间）。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

OUT = ROOT / "probes" / "out" / "p800_dense_sparse_probe.json"
DEFAULT_DEVICE = os.environ.get("P800_PROBE_DEVICE", "cuda:1")
# 驱动级 kernel exception 特征（flag-fixes history / known-issues #5）
XID_RE = re.compile(r"kl3ChannelCheckErrors|A kernel exception|status= ?(?:299|7\d\d)"
                    r"|KL_XID|noc idle timeout|unspecified launch failure")
SIMPLE_ITEMS = ["env", "registry", "api_landing", "linear_native",
                "layer_norm_native", "native_layer_norm_native", "softmax_native",
                "softmax_private_native", "gelu_native", "flaggems_registry",
                "efficient_attention", "sparse_mm_native", "gelu_flaggems_tanh",
    "sparse_upstream_triton"]
FORKED_ITEMS = ["dispatch_keys", "mm_shape_sweep", "flaggems_accuracy",
                "sparse_upstream_triton"]
DEFAULT_ITEMS = SIMPLE_ITEMS + ["dispatch_keys", "mm_shape_sweep", "flaggems_accuracy"]


def emit(result) -> None:
    print("PROBE_JSON " + json.dumps(result, ensure_ascii=False))


def _simple_item(name: str, dev: str):
    import _p800_dense as D
    import _p800_dispatch as K
    import _p800_efficient_attention as EA
    import _p800_flaggems as FG
    import _p800_sparse as SP
    from _p800_common import env_snapshot, registry_snapshot, t

    table = {
        "env": lambda d: {**env_snapshot(), "device": d,
                          "device_name": t().cuda.get_device_name(t().device(d))},
        "registry": lambda d: registry_snapshot(d),
        "api_landing": K.api_landing,
        "linear_native": D.probe_linear_native,
        "layer_norm_native": D.probe_layer_norm_native,
        "native_layer_norm_native": D.probe_native_layer_norm_native,
        "softmax_native": D.probe_softmax_native,
        "softmax_private_native": D.probe_softmax_private_native,
        "gelu_native": D.probe_gelu_native,
        "gelu_flaggems_tanh": D.probe_gelu_flaggems_tanh,
        "flaggems_registry": FG.probe_flaggems_registry,
        "efficient_attention": EA.probe_efficient_attention,
        "sparse_mm_native": SP.probe_sparse_mm_native,
    }
    return table[name](dev)


def fork(args: list[str], dev: str, timeout: float) -> dict:
    """跑一个子探针 → {rc, result, stderr_tail, xid, elapsed_s}。"""
    env = dict(os.environ)
    env["P800_PROBE_CHILD"] = "1"           # 子探针: 只跑、只输出，不核对设备/不落盘
    for k in ("XPU_ENABLE_PROFILER_TRACING", "XPU_CUPTI_ENABLE_DEVICE"):
        env.pop(k, None)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--device", dev, *args]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=str(ROOT), env=env)
    except subprocess.TimeoutExpired as e:
        return {"rc": "timeout", "result": None, "xid": False,
                "elapsed_s": round(time.time() - t0, 1),
                "stderr_tail": (e.stderr or b"").decode(errors="replace").splitlines()[-4:]
                if isinstance(e.stderr, bytes) else (e.stderr or "").splitlines()[-4:]}
    err = p.stderr or ""
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("PROBE_JSON ")]
    result = None
    if line:
        try:
            result = json.loads(line[-1][len("PROBE_JSON "):])
        except ValueError:
            result = None
    tail = [ln[:200] for ln in err.splitlines()
            if ln.strip() and "SYMBOL_REWRITE" not in ln and "XCCL" not in ln][-4:]
    return {"rc": p.returncode, "result": result, "xid": bool(XID_RE.search(err)),
            "elapsed_s": round(time.time() - t0, 1), "stderr_tail": tail}


def _fail(f: dict) -> dict:
    """子探针失败时的记录体（不含大对象）。"""
    return {"fork_failed": True, "rc": f["rc"], "stderr_tail": f["stderr_tail"],
            "elapsed_s": f["elapsed_s"]}


def run_dispatch_keys(dev: str, timeout: float):
    import _p800_dispatch as K

    out = {}
    for op in K.list_op_ids():
        for key in ("AutogradCUDA", "CUDA"):
            f = fork(["--dk-op", op, "--dk-key", key], dev, timeout)
            out.setdefault(op, {})[key] = f["result"] or _fail(f)
            if f["xid"]:
                return out, f"kernel exception at {op}/{key}"
    return out, None


def run_mm_shape_sweep(dev: str, timeout: float):
    """aten::linear 在 flag_gems.enable 后的落点（mm）逐形状对照。

    容器初始环境（pid 1 environ）默认 ``KLX_USE_AUTOTUNE=0`` + ``USE_FLAGGEMS=1``:
    =0（固定 256³, 容器默认）跑全部形状; =1（显式开启, 逐形状 autotune 编译
    很慢）只跑缺陷边界附近的代表形状——两种模式的结论不同, 必须分别登记。
    """
    import _p800_flaggems as FG

    out = []
    plan = [("fp16", m, k, n, 0) for m, k, n in FG.MM_SHAPES]
    plan += [("fp16", m, k, n, 1) for m, k, n in ((128, 128, 128), (128, 128, 72), (256, 256, 256), (1024, 1024, 1024))]
    plan += [("bf16", m, k, n, 0) for m, k, n in ((128, 128, 128), (1024, 1024, 1024))]
    plan += [("fp32", m, k, n, 0) for m, k, n in ((128, 128, 128), (1024, 1024, 1024))]
    for dn, m, k, n, autotune in plan:
        f = fork(["--mm-case", dn, str(m), str(k), str(n), str(autotune)], dev, timeout)
        out.append(f["result"] or {"dtype": dn, "M": m, "K": k, "N": n,
                                   "KLX_USE_AUTOTUNE": autotune, **_fail(f)})
        if f["xid"]:
            return out, f"kernel exception at mm {dn} {m}x{k}x{n} autotune={autotune}"
    return out, None


def run_flaggems_accuracy(dev: str, timeout: float):
    """逐 (dtype × 用例) 分叉。某格 kernel exception 后, 同族标签（同一算子
    前缀）在其余 dtype 上一律跳过——不反复触发同一个会崩的 kernel。"""
    import _p800_flaggems as FG

    def family(tag: str) -> str:
        return "native_layer_norm" if tag.startswith("native_") else tag.split("_")[0]

    out, banned = {}, {}
    # autotune=1（显式开启; 容器默认是 0）只补 mm/addmm 落点的用例, 其余与 autotune 无关
    autotune1_tags = {"linear_2d_bias", "linear_3d_bias", "linear_grad"}
    for dn in ("fp16", "bf16", "fp32"):
        out[dn] = {}
        for tag in FG.case_tags(dn):
            if family(tag) in banned:
                out[dn][tag] = {"skipped": f"kernel exception in sibling cell {banned[family(tag)]}"}
                continue
            f = fork(["--fg-case", dn, tag, "0"], dev, timeout)
            out[dn][tag] = f["result"][tag] if f["result"] else _fail(f)
            if f["xid"]:
                out[dn][tag]["device_kernel_exception"] = True
                banned[family(tag)] = f"{dn}/{tag}"
        for tag in autotune1_tags:                   # 该族未崩才补显式 autotune 模式
            if family(tag) in banned:
                out[dn][f"{tag}@autotune1"] = {"skipped": f"kernel exception in sibling {banned[family(tag)]}"}
                continue
            f = fork(["--fg-case", dn, tag, "1"], dev, timeout)
            key = f"{tag}@autotune1"
            out[dn][key] = f["result"][tag] if f["result"] else _fail(f)
            if f["xid"]:
                out[dn][key]["device_kernel_exception"] = True
                banned[family(tag)] = f"{dn}/{key}"
    if banned:
        out["_kernel_exception_cells"] = banned
    return out, None


def run_sparse_upstream_triton(dev: str, timeout: float):
    """上游 519ea4f3 Triton CSR kernel 逐格对照。逐格分叉: 上游 kernel 在部分
    形状上把进程硬退出（P800 实测 1024x64x512 fp16, 无 Python 异常）。"""
    import _p800_sparse as SP

    out = {"sha256": None, "loaded_from": None, "note": None, "cases": []}
    head = fork(["--up-head"], dev, timeout)
    if head["result"]:
        out.update({k: head["result"].get(k) for k in
                    ("sha256", "loaded_from", "note", "skipped")})
    else:
        out["head_fork_failed"] = _fail(head)
    for (m, k, n, dens) in SP.UPSTREAM_SHAPES:
        for dn in ("fp32", "fp16", "bf16"):
            f = fork(["--up-case", dn, str(m), str(k), str(n), str(dens)],
                     dev, timeout)
            if f["result"]:
                out["cases"].append(f["result"])
            else:
                out["cases"].append({"dtype": dn, "shape": [m, k, n],
                                     "crashed": True, **_fail(f)})
    return out, None


def _forked_item(name: str, dev: str, timeout: float):
    fn = {"dispatch_keys": run_dispatch_keys, "mm_shape_sweep": run_mm_shape_sweep,
          "flaggems_accuracy": run_flaggems_accuracy,
          "sparse_upstream_triton": run_sparse_upstream_triton}[name]
    return fn(dev, timeout)


# ───────────────────────────── 设备空闲核对 / 结果合并 ─────────────────────────────
def physical_index(dev: str) -> int:
    idx = int(dev.split(":")[1]) if ":" in dev else 0
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    return int(vis.split(",")[idx]) if vis else idx


def card_memory_mib(phys: int):
    try:
        txt = subprocess.run(["xpu-smi"], capture_output=True, text=True,
                             timeout=30).stdout
    except Exception:  # noqa: BLE001
        return None, None
    lines = txt.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^\|\s*(\d+)\s+\S", ln)
        if m and int(m.group(1)) == phys:
            for nxt in lines[i + 1:i + 4]:
                mm = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", nxt)
                if mm:
                    return int(mm.group(1)), int(mm.group(2))
    return None, None


def load_results() -> dict:
    if OUT.is_file():
        try:
            return json.loads(OUT.read_text())
        except ValueError:
            pass
    return {"meta": {}, "items": {}}


def save_results(res: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=str(ROOT), timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--item", action="append",
                    help=f"单项（可重复）。可选: {sorted(SIMPLE_ITEMS + FORKED_ITEMS)}")
    ap.add_argument("--isolated", action="store_true", help="每项独立子进程（默认项）")
    ap.add_argument("--timeout", type=float, default=1800, help="单个子进程超时秒数")
    ap.add_argument("--allow-busy", action="store_true", help="目标卡被占用时仍运行")
    # ── 内部: 子探针参数（由 fork() 生成, 不面向用户）──
    ap.add_argument("--dk-op"), ap.add_argument("--dk-key")
    ap.add_argument("--mm-case", nargs=5, metavar=("DTYPE", "M", "K", "N", "AUTOTUNE"))
    ap.add_argument("--fg-case", nargs=3, metavar=("DTYPE", "TAG", "AUTOTUNE"))
    ap.add_argument("--up-head", action="store_true")
    ap.add_argument("--up-case", nargs=5, metavar=("DTYPE", "M", "K", "N", "DENS"))
    args = ap.parse_args()
    dev = args.device
    from _p800_common import env_snapshot

    import _p800_sparse as SP                       # --up-head / --up-case 子分支用

    meta_env = env_snapshot()                       # 进程启动处的环境（任何探针模块导入之前）

    # 子探针分支
    if args.dk_op:
        import _p800_dispatch as K

        emit(K.run_key_probe(args.dk_op, args.dk_key, dev))
        return 0
    if args.mm_case:
        import _p800_flaggems as FG

        dn, m, k, n, au = args.mm_case
        emit(FG.mm_case(dev, dn, int(m), int(k), int(n), int(au)))
        return 0
    if args.fg_case:
        import _p800_flaggems as FG

        emit(FG.fg_case(dev, *args.fg_case))
        return 0
    if args.up_head:
        emit(SP.probe_sparse_upstream_triton(dev))
        return 0
    if args.up_case:
        dn, m, k, n, dens = args.up_case
        emit(SP.upstream_case(dev, dn, int(m), int(k), int(n), float(dens)))
        return 0
    items = args.item or (DEFAULT_ITEMS if args.isolated else SIMPLE_ITEMS)
    unknown = [i for i in items if i not in SIMPLE_ITEMS + FORKED_ITEMS]
    if unknown:
        ap.error(f"未知 item: {unknown}")

    def run_one(name: str):
        """→ (result, why): why 非空表示该项中断（异常/子进程 kernel exception）。"""
        try:
            if name in FORKED_ITEMS:
                return _forked_item(name, dev, args.timeout)
            if args.isolated:
                f = fork(["--item", name], dev, args.timeout)
                if f["xid"]:
                    return f["result"], f"kernel exception in {name}: {f['stderr_tail']}"
                if f["result"] is None:
                    return None, f"fork failed rc={f['rc']} {f['stderr_tail']}"
                return f["result"].get("result"), f["result"].get("aborted")
            return _simple_item(name, dev), None
        except Exception:  # noqa: BLE001
            return None, traceback.format_exc()[-600:]

    if os.environ.get("P800_PROBE_CHILD") == "1":
        result, why = run_one(items[0])
        emit({"result": result, "aborted": why})
        return 0

    # ── 顶层: 设备空闲核对 → 逐项运行 → 合并保存 ──
    phys = physical_index(dev)
    used, total = card_memory_mib(phys)
    if used is None:
        print(f"[probe] WARN: xpu-smi 未能解析物理卡 {phys} 的显存, 无法核对空闲")
    elif used > 0 and not args.allow_busy:
        print(f"[probe] REFUSE: 物理卡 {phys}（{dev}）已占用 {used} MiB / {total} MiB; "
              "换卡或显式 --allow-busy（数字不可用于性能结论）")
        return 2
    print(f"[probe] device={dev} (物理卡 {phys}, used {used} MiB / {total} MiB)")

    res = load_results()
    res["meta"] = {**meta_env, "device": dev, "device_name_physical": phys,
                   "git_commit": _git_commit(),
                   "xpu_smi_used_mib_at_start": used}
    stopped = None
    for name in items:
        print(f"[probe] === {name}  ({_dt.datetime.now().strftime('%H:%M:%S')})")
        t0 = time.time()
        result, why = run_one(name)
        res["items"][name] = {
            "captured_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.time() - t0, 1), "result": result}
        if why:
            res["items"][name]["aborted"] = why
            print(f"[probe] ABORT {name}: {why}")
            stopped = name
            break
        print(f"[probe] {name} done in {res['items'][name]['elapsed_s']}s")
    save_results(res)
    print(f"[probe] JSON: {OUT}" + (f" (stopped at {stopped})" if stopped else ""))
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
