# DPA4 tensor-feature patch 复审意见

复审日期：2026-11-05

结论：**当前 `patches/` 目录里的材料不是一份可直接应用的完整更新补丁；其中部分 \(l=2\) 方案有较好的源码和测试依据，但 legacy PT bridge 快照有接口断裂，合并前需要整理和验证。**

## 审计范围

本次检查了：

- `dpa4-vector-basis.patch`；
- `source_recovery_20261105/` 中的源码快照和 `manifest.json`；
- DPA4-LES 当前的 `tensor_features.py`、`l2_fitting.py`、`native_tensor.py` 和相关测试。

目录里的 `dpa4-vector-basis.patch` 与上次审计时相同，仍只修改 dpmodel `DescrptDPA4.call_graph` 的可选 \(l=1\) 返回。`source_recovery_20261105/` 是快照和哈希清单，不是 unified diff，也没有包含一份能将所有快照改动应用到目标仓库的更新 `.patch` 文件。当前 dpmodel/pt_expt 的显式 \(l=2\) 接口实际由 DPA4-LES 的 runtime 扩展实现；快照另含一套 legacy PT/CACE bridge 方案，两者不能视为同一接口。

## 发现

### 高：恢复的 legacy PT/CACE bridge 调用了不存在的安装函数

`source_recovery_20261105/bridge/.../descriptor.py.snapshot` 的 `enable_tensor_l2()` 导入并调用：

```python
from deepmd_dpa4_les.tensor_features import install_pt_l2_patch
install_pt_l2_patch()
```

但当前 [`deepmd_dpa4_les/tensor_features.py`](../deepmd_dpa4_les/tensor_features.py) 定义的是 `install_tensor_feature_patch()`，它只把命名特征接口安装到 dpmodel `DescrptDPA4`（并供 pt_expt 使用）；没有 `install_pt_l2_patch`。因此若按该快照恢复 CACE bridge，启用 `dpa4_l2` 会因导入错误而失败。

此外，快照中的 `DeepmdDPA4Input` 使用 legacy `DescrptSeZM.forward_with_edges(..., return_tensor_l2=True)`；不能直接把 dpmodel 的 runtime monkey patch 当成这个 legacy PT 方法的实现。

**建议：** 明确只保留一条目标后端路径，或为 legacy PT 实现真实且有测试的专用接线；不要让 PT bridge 调用仅服务于 dpmodel 的安装函数。

### 中：当前 `.patch` 没有包含更新的 \(l=2\) 功能或 bridge

`dpa4-vector-basis.patch` 没有变化，也不包含 `return_tensor_l2`、\(l=2\) 拟合头、模型调用接线或新测试。恢复目录里的 `.snapshot` 文件不能由 `git apply` 直接应用。

**建议：** 若目标是交付完整功能，生成并审查真实 unified diff，至少覆盖目标描述符接口、拟合头、模型调用、配置注册和测试；如果这些功能由 DPA4-LES runtime 扩展提供，应将其作为独立交付单元说明，而非称作 DeePMD 源码 patch。

### 中：legacy `forward_with_edges` 的返回类型文档与实际返回不一致

快照中的 [`sezm.py.snapshot`](./source_recovery_20261105/deepmd-kit-3.2.0/deepmd/pt/model/descriptor/sezm.py.snapshot) 在 `return_tensor_l2=True` 时返回三元组 `(descriptor, latent, tensor_l2)`，但 Returns 部分仍只描述二元组。调用方和静态类型工具无法从文档/注解清楚获知第三项。

**建议：** 文档和类型注解明确区分默认二元组与启用 \(l=2\) 时的三元组，并为 descriptor 的高层 `forward` 是否支持该选项作出明确决定。快照里的高层 `forward` 调用没有转发 `return_tensor_l2`；CACE adapter 虽直接调用 `forward_with_edges`，但其他常规 descriptor 调用仍无法请求 \(l=2\)。

### 低：一组 CACE 协变测试未确保测试矩阵属于 SO(3)

`bridge/.../tests/test_dpa4.py.snapshot` 用 `torch.linalg.qr` 生成旋转矩阵，但没有校正行列式。QR 结果可能满足 `det(R)=-1`，即测试镜像变换，而不是只测 SO(3) 旋转。该测试可能将反射性质混入旋转协变验收。

**建议：** 像当前 [`tests/test_tensor_features.py`](../tests/test_tensor_features.py) 的 `rotation()` 一样，断言或修正 `det(R)>0`，确保只生成 proper rotation。

## 已有的正面证据

- 当前 [`tensor_features.py`](../deepmd_dpa4_les/tensor_features.py) 提供显式命名的 `scalar`、`vector` 和 `tensor_l2` 输出；高阶特征与标量特征由同一次 `_run_graph` 产生。
- 当前 [`l2_fitting.py`](../deepmd_dpa4_les/l2_fitting.py) 使用通道不变量系数混合五分量 \(l=2\) 特征，再映射为对称无迹矩阵，并加上标量单位张量部分。
- [`tests/test_tensor_features.py`](../tests/test_tensor_features.py) 覆盖输出形状/dtype、单次主干调用、参数梯度、一般 proper rotations 下 \(l=1/l=2\) 映射、正定选项、序列化和有限差分。
- 这些测试的存在支持 dpmodel/pt_expt 路径采用自身的 packed 基底映射。此前把 legacy PT 的 \(l=1\) packed 符号直接套用到 dpmodel 的疑虑不应作为已确认缺陷；两种后端的约定需要分别验证。

## 测试状态与合入建议

本次尝试通过测试运行工具执行 `tests/test_tensor_features.py`，但运行器报告未发现该文件中的测试；Python 环境配置工具同时报告当前未选择 Python 环境。因此本次没有独立运行测试，以上测试覆盖情况来自代码检查，不代表测试已通过。

建议以可应用的统一补丁或单独 runtime 扩展作为交付物，删除/更新不一致的 bridge 快照，修正 legacy PT 返回类型和旋转测试，然后在目标 Python 环境中实际运行 tensor-feature 测试及相关模型回归测试。
