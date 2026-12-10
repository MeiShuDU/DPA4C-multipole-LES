# DPA4 极化率监督旁路模型

`dpa4_polar` 使用 DPA4 的标量与 l=2 特征直接预测原子极化率，并求和得到体系总极化率。
它仅使用极化率标签训练，不构建 E/F 头、charge/dipole 头或 LES kernel。
本模型用于在给定 MD 构型上推理极化率；动力学仍由另一个完整 E/F 势驱动。

## 配置

established 的完整输入是 `examples/dpa4_polar_bypass.json`（逐字来自 perchlorate campaign 的正式跑），`examples/dpa4_polar_bypass_smoke.json` 是它的 GPU 冒烟变体。
下面只摘出模型与 loss 的关键字段；数据路径是绝对路径，换数据集时复制一份再改副本。
使用安装了本插件的 DeePMD-kit 3.2.0 `pt_expt` 环境运行：

```bash
python -m deepmd --pt-expt train input.json
```

模型与 loss 的关键字段如下：

```json
{
  "model": {
    "type": "dpa4_polar",
    "type_map": ["O", "H"],
    "atom_exclude_types": [],
    "descriptor": {
      "type": "dpa4",
      "rcut": 6.0,
      "sel": 120,
      "channels": 32,
      "lmax": 2,
      "mmax": 2,
      "n_blocks": 2
    },
    "fitting_net": {
      "type": "dpa4_polar",
      "precision": "float64",
      "seed": 19,
      "shift_diag": true
    }
  },
  "loss": {"type": "tensor", "pref": 0.0, "pref_atomic": 1.0}
}
```

在各 DeePMD `set.*` 中提供 `atomic_polarizability.npy`，每帧包含原子顺序下的完整 3x3 张量。
使用原生 tensor loss、统计、优化器、学习率调度与 checkpoint 重启流程，不需要修改 trainer。
若设置 `atom_exclude_types`，这些元素的输出和 loss 被掩码，但它们仍参与邻居环境和 DPA4 消息传递。
高氯酸盐的既有原子标签归属使用 `[1,2,3,6]`，对应类型表 `O H Au Cs Ca Na Cl Of`；普通水示例不预设这种归属。

## 读出与单位

每个原子的极化率由标量乘单位阵，以及 l=2 特征的线性投影对应的对称无迹张量相加得到。
现有 `DPA4LinearPolarFitting` 负责规范化和 l=2 到笛卡尔张量的转换。
标量使用描述符的 scalar readout，l=2 使用主干末层保留的高阶特征，一次主干前向同时得到二者。
l=1 仍可作为主干内部表示参与消息传递，但无需额外的矢量输出或矢量二次积读出。

`shift_diag=true` 时，读出有可训练的逐元素各向同性偏置，并加上原生输出统计中该元素张量平均迹对应的各向同性部分。
任何固定的非各向同性统计分量都不会加到实验室坐标系，避免破坏旋转协变性。
`shift_diag=false` 时不使用这些偏置。
主干和直接线性读出均接受极化率 loss 的梯度。
输出使用标签的单位与符号，不乘 LES 的介电或单位换算系数，也不施加正定约束。

## 推理与记录

公开入口与原生 PolarModel 一致：

```python
prediction = model(coord, atype, box=cell)
atomic_alpha = prediction["polar"]         # (frames, atoms, 3, 3)
cell_alpha = prediction["global_polar"]    # (frames, 3, 3)
mask = prediction["mask"]
```

`cell_alpha` 等于被掩码后的 `atomic_alpha` 之和。
支持原生周期邻居表 `forward_lower` 和显式图入口；常规 checkpoint 使用原生 `ModelWrapper` 严格载入。
运行时不请求坐标或晶胞导数，因此不计算力与 virial。
当前验证范围是单进程 CPU eager 训练与推理；尚未验证 GPU、编译导出或跨 rank 部署，不应据此宣称支持这些路径。

项目中 `campaign_perchlorate/md/polar_observer.py` 已接受 `dpa4_polar` checkpoint，保持每个生产步记录一个体系张量。
它按元素名称映射 MD 与 checkpoint 的类型顺序，并只在原子快照步传回原子张量，避免不必要的逐步 CPU 拷贝。
该 observer 同时继续支持原有 native polar checkpoint。

## 验证

`tests/test_polar_model.py` 覆盖标准配置构建、周期多帧推理、旋转协变、原子置换、输出排除、虚拟原子、体系求和、梯度、序列化、严格 checkpoint 重载，以及只有极化率标签的 CLI 训练和续训。
项目 campaign 中的 observer 测试覆盖两类 polar checkpoint、每步 HDF5 输出、类型顺序映射和 checkpoint 回退后的记录截断恢复。
验证中的小型数据与少量更新用于检查实现，不是精度或收敛结论。
