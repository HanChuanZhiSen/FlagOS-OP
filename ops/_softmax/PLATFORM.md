# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 解析反向） |
| h2f 边界 | 厂商 h2f **仅支持 Half**（bf16/fp32 报 "conversion is supported for Half type only", 实证）→ 回退 fp32 域计算 + cast（数学等价） |
| 调用关系 | F.softmax → aten::softmax（ops/softmax）→ 内部落点 _softmax 原语; 单独注册原语时公开 API 不经 Python 注册面（op 层 public_hits=1 取证） |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身（本栈复现）; 原语算子两条备选
  真机排除: CE 键集 redispatch（**逐位一致可行**——_softmax 组合即内核
  分发 wrapper, 三 dtype + h2f 真机逐位）与 ``.out`` 重载绑定。
- **采用口径**: 只绑 ``_softmax.out`` 重载（native_layer_norm.out 同款
  规避口径——``.default`` 无法单独绑定, 裸名绑定连 ``.default`` 拦截
  致回环）: ``.default`` 保持原生消费, ``.out`` 由直调 impl 借道原生
  ``.default`` 后写回。成对计数经 ops.softmax 直调显式 ``.out``。
- **边界**: 生产注册仍 AutogradCUDA; 直接 ``.default`` 消费为原生直通
  （基键口径边界, 如实登记）。
