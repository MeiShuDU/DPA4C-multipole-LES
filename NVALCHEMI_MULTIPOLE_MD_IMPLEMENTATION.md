# nvalchemi 上运行 DPA4-LES 多极模型：实现细则

本文规定如何让 `deepmd_lr.nvalchemi` 正确加载并运行 DPA4-LES 与
DPA4C-LES 多极模型的 GPU 分子动力学。这里的目标是**完整 LES 多极能量、
力和 virial**，不是仅成功读取 checkpoint，也不是把多极模型当作
monopole charge 模型运行。

> **当前状态：设计规格，不代表功能已经实现。** nvalchemi 当前的分区
> driver 只汇总电荷，并调用 monopole long-range 路径；不能据此运行
> DPA4-LES-MULTIPOLE 或 DPA4C-LES-MULTIPOLE 的完整物理模型。


## 1. 目标与第一版边界

第一阶段应支持：

- DeePMD-kit PyTorch 实验后端中已注册、可由 checkpoint 重建的 DPA4-LES
  和 DPA4C-LES 多极模型；
- 未压缩模型；
- 全周期三维 bulk cell；
- nvalchemi 的单 GPU 全体系路径及后续多 GPU 空间分区；
- 完整的 NVE/NVT MD 能量与力；virial 正确后再开放 NPT/NPH。

第一阶段**不**支持：

- DPA4C 压缩模型。其多极读出需要浅层等变矩，而当前压缩 CUDA 路径
  不输出这些矩；插件当前也会拒绝该组合；
- slab 或部分周期边界。LES 多极模型只选择全周期或 isolated boundary，
  nvalchemi 分区 MD 当前只接受至少两个周期方向；
- 只因为模型能被 `load_model` 重建，就宣称 evaluator 支持它；
- 将 LES 多极模型转换为 nvalchemiops 的纯标量 PME/monopole kernel。

isolated 分子/团簇可继续通过插件支持的 ASE `LongRangeCalculator` 路径运行；
它不是本规范中的 GPU 分区 MD 目标。

## 2. 现有执行路径及缺口

`build_evaluator` 调用 `deepmd_lr.ase.load_model`，后者读取 checkpoint
中的 `model_params`，通过 DeePMD-kit `get_model` 重建模型并严格检查权重。
因此模型 entry point、插件依赖和 LES kernel 必须在 evaluator 所用环境中
已注册、可导入。

`evaluate_partitioned` 当前的主要流程是：

1. 在各分区调用 `forward_common_lower_graph` 计算短程能量和力；
2. 从共享特征获得 charge head 输出；
3. 只汇总每个 owned atom 的原始电荷；
4. 在 gather/home device 上调用 `_long_range_global`，计算并微分
   monopole long-range energy；
5. 把 `dE/dq` 回传到各分区，补上 charge-response force。

DPA4-LES 的 `_long_range` 另外还预测永久偶极、可选四极矩、可选极化率，
并调用 `LESMultipoleEnergy`。DPA4C-LES 除电荷外，还需要从 DPA4C
descriptor 的未压缩计算中捕获浅层角向矩，再由读出网络得到原子偶极和
极化率。两者都需要多极预测对坐标和 descriptor 的响应力；启用 virial
时还需要相同响应路径对 strain 的导数。当前 nvalchemi 通用 driver 没有
这些张量的汇总和 cotangent 回传。

另有边界接口不一致：nvalchemi 的 `check_long_range_boundary` 读取
`term.pbc`，而 `LESMultipoleEnergy` 以 `boundary`（periodic/isolated）
表达边界。构造成功与否不能替代数值正确性验证。

## 3. 设计原则

### 3.1 分开局域预测和全局 LES

每个原子只由一个分区拥有。各分区仅为 owned atoms 产生模型的局域输出；
ghost atoms 仅用于 descriptor 邻域，不可重复计入全局多极矩。

全体系的电荷投影和 LES 相互作用只在 gather/home device 上执行一次。
不能在每个空间分区各自执行周期 LES，再把能量简单求和。

### 3.2 不建立跨 GPU 的长 autograd 图

局域网络保留在产生其输出的设备上。把 owned-atom 输出以 device-to-device
方式汇总到 home device 时，显式建立全局求导变量；全局 LES 返回各输出的
cotangent，再逐分区执行局部 VJP，将多极响应传回局域模型和几何。

这延续现有 `dE/dq` charge-response force 的分布式设计，不依赖跨设备
autograd 图长期存活。

### 3.3 E、F、virial 必须来自同一个能量定义

总能量定义为

$$
E_{\mathrm{total}} = E_{\mathrm{SR}} + E_{\mathrm{LES}}(R, H, q, u, Q, \alpha).
$$

其中 LES 可按模型配置使用 charge \(q\)、永久偶极 \(u\)、四极矩 \(Q\)
以及诱导极化率 \(\alpha\)。返回的力必须包括对显式坐标的直接导数和所有
由模型预测的多极量随结构变化产生的响应项。virial 也必须包括长程项的
cell/strain 导数和局域多极读出的 strain 响应。

## 4. 建议的内部接口

新增或提取一个模型侧的局域输出接口，供 nvalchemi 的 lower-graph 流程调用。
名称可按现有代码风格调整，但语义和返回信息应稳定，例如：

```python
local = model.local_long_range_outputs(
    captured_features=...,
    graph=...,
    n_owned=...,
    atype=...,
    charge_spin=...,
)
```

建议返回每个 owned atom 的可微输出，并保留其与本分区 capture/graph 的
映射：

| 输出 | 形状（每分区 owned atoms） | 说明 |
|---|---|---|
| `raw_charge` | `(n_owned,)` | 投影前电荷；全局 total-charge projection 在 gather device 做 |
| `dipole` | `(n_owned, 3)` 或 `None` | 永久偶极 `u` |
| `quadrupole` | `(n_owned, 3, 3)` 或 `None` | 四极矩 `Q`，遵循 LES/STF 约定 |
| `polarizability` | `(n_owned, 3, 3)` 或 `None` | 若 induction 开启，传给 LES 的 alpha |
| `autograd context` | 不作为公共 tensor 输出 | 用于将全局 cotangent 回传本地计算图 |

接口须保留本地需要的原子索引、owned mask、edge index、edge vector、
descriptor capture，以及 strain leaf；不要从输出值重建模型计算图。

### 4.1 DPA4-LES 适配

- 复用 `DPA4LESModel._long_range` 中现有的 charge 投影、`multipole_fitting`
  或 native tensor head、`alpha_fitting`/native alpha head，以及
  `induction_enabled` 语义。
- 从 nvalchemi 已运行的共享 descriptor/feature capture 计算头部输出；
  不要为多极头重新运行第二遍 descriptor。
- 训练输入中禁用的 multipole head 应返回 `None`，而不是伪造非零矩；
  若 LES API 用零矩占位，必须与 ASE/full-forward 路径完全一致。
- 接口返回**投影前电荷**以便全局投影的梯度正确传回 charge head；其余
  多极量按模型已有单位和输出尺度传递，不在 evaluator 中重复缩放。

### 4.2 DPA4C-LES 适配

- 在各分区 `forward_common_lower_graph` 期间显式启用 DPA4C tensor capture；
  nvalchemi 不能假设普通 backbone capture 自动包含 `scalar`、`rot_mat`
  和 `moments`。
- 使用插件已有的 graph/tensor feature 组装逻辑和已训练的
  `dpa4c_readout` 输出 dipole/alpha；按 owned indices 取值。
- 共享 capture 必须与 energy/charge 所用的同一遍未压缩 descriptor 计算
  对应；不可额外构建另一张邻居图再读矩。
- 保持 `dpa4c_readout_config` 的 architecture、尺度和 induction 设置；
  CG readout 与 scalar-gated readout 都应通过同一个接口提供张量输出。
- 模型初始化或 evaluator 创建时，遇到压缩模型应显式报错，并说明当前
  DPA4C 多极读出依赖未压缩角向矩；不可静默退回 monopole。

## 5. 全局能量、梯度和力的组装

### 5.1 Gather 与约束

对每个 partition，仅收集 owned atoms 的 `raw_charge` 及启用的多极量，
并按全局 atom id 写入 home-device tensor。为全局变量建立独立 autograd
leaf，再在一个函数中完成：

1. charge total projection 及训练/运行设置允许的 charge filter；
2. 调用模型自己的 `LESMultipoleEnergy`，传入 cell、mask、`q/u/Q/alpha`；
3. 通过 LES 返回的能量和 induced response 计算全局长程能量；
4. 对全局能量分别求对坐标、cell/strain、投影前电荷及每种启用多极量
   的梯度。

投影、filter 和 dielectric/output scaling 的位置必须与模型现有
ASE/full-forward 路径一致。尤其不能用报告用的 screened charge 替代
LES kernel 所需的物理 charge，也不能在 gather 和 model head 两处重复应用
`charge_scale` 或 `sqrt(eps_inf)`。

### 5.2 局部响应反传

将全局 LES 对每种局部输出的梯度按 owned atom id 切回原分区。每个分区
构造等价于以下局部标量的 VJP：

$$
L_p =
\sum_{i\in p} \left[
g^q_i q^{\mathrm{raw}}_i +
g^u_i \mathbin{\cdot} u_i +
g^Q_i : Q_i +
g^\alpha_i : \alpha_i
\right],
$$

其中只包含该模型实际启用的量，\(g\) 是全局 LES 返回的 cotangent。
对本地模型 capture、edge vectors、node coordinates 和 strain 求导，得到
多极读出经 descriptor 回到坐标的响应力与 virial。

实现时优先复用现有 `_charge_response_force` 的“两阶段 VJP”模式：先对
本地 capture 求输出 cotangent，再经本地 edge/coordinate 图回传。DPA4C
需特别保证角向矩 capture 对 edge/coordinate 的链路完整；不能仅对
独立的 `tensor_output` 求参数梯度而遗漏几何梯度。

最终结果为：

```text
force  = force_short_range
       + force_LES_direct_coordinates
       + force_charge_response
       + force_dipole_response
       + force_quadrupole_response
       + force_polarizability_response

virial = virial_short_range
       + virial_LES_direct_strain
       + virial_local_output_response
```

实际没有启用的项应省略。总能量只累加一次；分配到原子上的 long-range
atomic energy 如需保留，应明确它仅是 attribution，其和必须等于 LES
总能量。

诱导极化时，`alpha` 与 LES 的 induced dipole response 必须处于同一个
可微能量图中。不能只把 induced dipole 用于结果报告，而不让其能量和
对 alpha 的梯度进入力。

### 5.3 Virial 与 NPT

strain 应同时作用于全局坐标、cell 和局域 edge vectors。全局 LES 的直接
cell/coordinate 应变梯度，与每个局域多极输出通过 descriptor 产生的
响应 virial 相加；再与短程 virial 相加。

在 NVE/NVT 力和能量验证通过之前，不开放 `compute_virial=True`。在
virial 通过有限差分和与 ASE 对照之前，不宣称支持 NPT/NPH。每原子
long-range virial 不在本实现范围内，调用时应显式拒绝，沿用插件现有
行为。

## 6. 边界和模型加载

### 6.1 边界统一

为 LES term 提供 nvalchemi 可验证的规范边界属性（例如只读 `pbc` 元组，
由 `boundary` 派生），或让 evaluator 使用一个正式的 boundary protocol，
而不是在 `check_long_range_boundary` 中对不同 term 名称做临时分支。

必须在模型建 term 时校验：

- periodic LES 对应 `(True, True, True)` 和有效 cell；
- isolated LES 对应 `(False, False, False)`，但当前 partitioned MD 的
  `_checked_pbc` 会拒绝少于两个周期轴，因此暂不通过 nvalchemi 分区路径；
- slab/mixed PBC 明确拒绝，报错说明当前 LES boundary 不支持。

第一版建议只接受 fully periodic 模型和结构，避免 isolated/MD periodicity
歧义。

### 6.2 Checkpoint 重建

集成必须覆盖 `build_evaluator(checkpoint, atoms, ...)` 的真实入口，而不只是
手工创建模型。测试应确认：

- DPA4 与 DPA4C 模型类型 entry point 均已安装注册；
- checkpoint 的 `model_params` 能构造正确的 LES 项和对应 multipole heads；
- `load_state_dict` 没有 missing/unexpected keys；
- evaluator 在复制到每个 device 后，模型配置、张量头和 LES 参数一致；
- `compress=True` 或压缩 checkpoint 在 DPA4C multipole 路径显式失败；
- 不支持的 `pbc` 和 boundary 在第一步 force 计算前失败。

## 7. 实施分阶段

### Phase 0：公共模型输出契约

- 定义并测试按 owned atoms 输出局域多极量的 model-side 接口。
- 先为模型的 ASE/full-forward 实现写一致性测试，确认输出 shape、单位、
  charge projection、alpha/induction 语义。
- 增加 LES term 与 nvalchemi 的边界协议。

### Phase 1：单 GPU nvalchemi MVP

- 只走一个 whole-system partition，未压缩模型。
- 将 DPA4 与 DPA4C 接入共享捕获和全局 LES 函数。
- 完成 energy、force、charge/multipole response、virial 数据结构；
  NPT 暂时关闭，直到 virial 检查完成。
- 与同一 checkpoint 的插件 `LongRangeCalculator` full-forward 结果比较。

单 GPU 阶段仍应保留 nvalchemi 的 GPU 积分状态和积分器，不要把每步
计算委托给 ASE calculator 后再宣称是 nvalchemi GPU MD。

### Phase 2：多 GPU空间分区

- 每个分区独立运行共享 short-range/backbone capture 和局域 heads；
- 多极输出只 gather owned atoms；
- home device 计算一次全局 LES；
- 全局输出 cotangent 按 owned atom 反 scatter 到各 device；
- 每个 device 本地 VJP 后通过全局 atom id scatter-add 响应力和响应
  virial，ghost 贡献按既有 force reverse-communication 规则归并。
- 不允许 autograd 图跨设备链接；所有 `.to(device)` 和 detach/cotangent
  位置必须经过梯度正确性测试。

### Phase 3：NPT/NPH 和性能优化

- 仅在 virial 正确后开放 barostat；
- profiling 确认每步的坐标、cell 和输出没有意外 host round-trip；
- 缓存 per-device replica、输出缓冲区和稳定 shape 的 LES 临时量；
- 对不同 device 数、partition 数和 skin 做正确性/性能联合测试；
- 单 GPU与多 GPU一致后再调节 gather、LES、VJP 的异步执行。

### Phase 4：压缩支持（可选，单独立项）

只有在 DPA4C 压缩 CUDA operator 能提供等价的 `l=1/l=2` 读出所需特征，
并保留正确的几何梯度时，才可开发 compressed multipole 路径。不能仅复用
压缩不变量能量输出，因为它不包含当前多极读出所需角向矩。

## 8. 测试与验收标准

### 8.1 加载和接口

- DPA4-LES 与 DPA4C-LES checkpoint 均能通过公共 `build_evaluator` 载入；
- 载入结果的模型类型、读出架构、LES 参数、induction 设置与 checkpoint
  相符；
- 多极输出对每个 owned atom 恰好出现一次；ghost 不进入全局 LES；
- DPA4C 压缩配置、slab boundary、isolated 分区 MD 均返回清楚错误。

### 8.2 单结构数值正确性

同一结构、cell、PBC、dtype 和模型参数下，与插件现有 ASE full-forward
比较：

- `energy_short_range`、`energy_long_range`、总能量；
- 全体系 forces；
- virial（如启用）；
- `q/u/Q/alpha`、induced dipole 及报告 scaling。

容差须按 dtype 和现有 kernel 数值误差显式设定，不能只比较总能量或只检查
输出 finite。确保每个模型已有的 `q/u/Q/alpha` 禁用组合也有覆盖。

### 8.3 导数验证

- 对若干原子坐标分量做中心有限差分，核对 nvalchemi force；
- 对 cell 做小幅对称 strain 有限差分，核对 virial；
- 单独比较 freeze 多极输出后的 LES 直接力与完整力，确认多极响应力
  没有漏掉、重复或符号相反；
- 检验 alpha/induced response 开关两种路径，确认关闭 induction 后 alpha
  不再进入 LES 力。

### 8.4 分区不变性与 MD

- 对同一构型比较 whole-system 单 GPU、两个及多个分区的能量、力和 virial；
- 对称映射设备/分区次序不改变结果；
- 长度合适的 NVE 测试中检查总能量漂移随 timestep 缩小而收敛；
- 通过上述基线后运行 NVT；virial 验收通过后再测试 NPT/NPH；
- 记录 warm-up 后的 ms/step、显存峰值、分区数量、模型是否压缩、
  日志/轨迹频率，并与 ASE 路径在同硬件同条件下比较。

验收重点是完整模型物理量和导数正确；性能提升不是正确性验收的替代。

## 9. 推荐代码改动边界

优先将改动分成三个清晰责任区：

1. **DPA4-LES 插件**：暴露受控、可测试的局域多极输出/capture API；
   不在 `deepmd_lr.nvalchemi` 中复制其 head 逻辑。
2. **deepmd-lr nvalchemi driver/evaluator**：增加 multipole output gather、
   全局 LES 求导、局部 cotangent VJP、设备汇总以及边界协议。
3. **两侧测试**：插件侧验证模型输出与 full forward；deepmd-lr 侧验证
   partitioning、nvalchemi evaluator、力/virial 和 MD 行为。

若短期无法在两仓库之间维护稳定插件协议，先在 deepmd-lr 的可选适配层
实现调用，但要把适配限制在模型类型检测/方法协议，不应复制完整
DPA4/DPA4C head 和 LES 物理逻辑。

## 10. 当前可用替代路径

实现完成前，使用 DPA4-LES/DPA4C-LES 插件支持的 ASE
`LongRangeCalculator` + ASE integrator 运行完整多极模型。不要把当前
nvalchemi monopole evaluator 的结果解释为多极模型结果：那会漏掉 LES
多极能量及相关响应力。
