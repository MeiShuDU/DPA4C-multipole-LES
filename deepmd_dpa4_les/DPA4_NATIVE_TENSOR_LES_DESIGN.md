# DPA4 下的 DeePMD 原生张量拟合与 LES 能量训练设计

## 目标

在 DPA4 描述符下实现 DeePMD 风格的标准偶极和极化率拟合，并将预测的逐原子偶极、极化率送入多极 LES kernel。LES 长程能量与短程 DPA4 能量共同构成模型能量，能量、力或 virial 损失必须能够沿 LES 计算图反向传播到张量拟合头和 DPA4 描述符。

整体关系为

$$
E_{\mathrm{total}}
= E_{\mathrm{SR}}^{\mathrm{DPA4}}
+ E_{\mathrm{LES}}(q,\boldsymbol{\mu},\mathbf{Q},
\boldsymbol{\alpha};\mathbf{r},\mathbf{H}) .
$$

其中，$q$ 是电荷头输出，$\boldsymbol{\mu}$ 是永久偶极，$\mathbf{Q}$ 是可选四极矩，$\boldsymbol{\alpha}$ 是逐原子极化率张量，$\mathbf{r}$ 与 $\mathbf{H}$ 分别是坐标与周期晶胞。LES kernel 产生的诱导偶极是响应量，不应与永久偶极混为一个拟合头。

## 关键现状与实现约束

1. DeePMD 原生 `dipole` / `polar` fitting 和 `TensorLoss` 已有实现，可参考 `deepmd/dpmodel/fitting/dipole_fitting.py`、`deepmd/dpmodel/fitting/polarizability_fitting.py` 及 `deepmd/dpmodel/loss/tensor.py`。
2. 这些原生 fitting 依赖描述符提供的旋转/等变输入 `gr`。标准偶极头把网络预测的局域系数与旋转基组合成向量；标准极化率头把局域矩阵变换为全局对称矩阵。
3. 当前 DPA4 的 `call_graph` 返回标量节点描述符和 `None`，并未提供上述 `gr`。因此**不能直接把现有 `DipoleFitting` / `PolarFitting` 接到 DPA4 输出**，也不能把 DPA4 的标量节点特征直接回归为笛卡尔分量后就称作旋转等变的标准张量拟合。
4. 当前 sibling 插件 `deepmd-dpa4-les` 的 `MultipoleFitting` 是另一种构造：不变量边 MLP 预测系数，再乘位移向量/外积基底得到协变偶极、四极矩；它不是 DeePMD 原生 `dipole` / `polar` fitting 接口。插件的 `alpha_net` 同样采用边系数乘各向同性和位移外积基底的极化率参数化。
5. `pt_expt` 的训练入口当前按 `loss.type` 选择一种损失。`type: "tensor"` 会构造 `TensorLoss`，而不是自动叠加 `EnergyLoss`。如果既有能量/力/virial 标签又有偶极/极化率标签，必须明确实现联合损失；若没有张量标签，则仍可仅以能量/力/virial 训练，由 LES 能量对张量头提供监督梯度。

## 张量表示与等变性

### 偶极

每个原子由 DPA4 张量/等变特征和局部环境预测永久偶极贡献。记等变基为 $\mathbf{B}^{(1)}_{i,a}$，拟合头给出不变系数 $c_{i,a}$，则一种 DeePMD 风格的协变收缩为

$$
\boldsymbol{\mu}^{\mathrm{perm}}_i
= \sum_a c_{i,a}\mathbf{B}^{(1)}_{i,a},
\qquad
\boldsymbol{\mu}^{\mathrm{perm}}
= \sum_i \boldsymbol{\mu}^{\mathrm{perm}}_i .
$$

对任意正交旋转 $\mathbf{U}$，实现必须满足

$$
\boldsymbol{\mu}^{\mathrm{perm}}_i(\mathbf{U}\mathbf{r})
= \mathbf{U}\boldsymbol{\mu}^{\mathrm{perm}}_i(\mathbf{r}) .
$$

### 极化率

用 DPA4 提供的二阶等变基，或由一阶基的对称外积构造二阶协变输出。一般写成

$$
\boldsymbol{\alpha}_i
= \sum_a d_{i,a}\mathbf{B}^{(2)}_{i,a},
\qquad
\boldsymbol{\alpha}
= \sum_i \boldsymbol{\alpha}_i ,
$$

并保证

$$
\boldsymbol{\alpha}_i(\mathbf{U}\mathbf{r})
= \mathbf{U}\boldsymbol{\alpha}_i(\mathbf{r})\mathbf{U}^{\mathsf T},
\qquad
\boldsymbol{\alpha}_i^{\mathsf T}
= \boldsymbol{\alpha}_i .
$$

允许拟合完整对称张量或受限的对角/基底系数形式，应通过配置显式选择。不要默认强制正定：只有具体 LES 响应模型及其物理目标要求正定时，才另行设计正定参数化或正则项。

### DPA4 接口方案

首选方案是在 DPA4 内部暴露可供 fitting 使用的、旋转协变的节点特征/张量基（至少包含偶极和极化率所需的角动量阶），并保留原有标量输出与默认能量路径不变。实现前需确认 DPA4 最终 block 的特征是否保留足够阶数；如果当前输出头已将等变通道完全收缩为标量，则应在收缩前增加受控的张量读出接口。

随后实现 DPA4 专用的原生风格 fitting 适配器，使其：

- 接收 DPA4 的张量特征，而不是伪造 `gr` 或重复运行描述符；
- 按 atom type、`sel_type` / 排除类型、padding mask 正确屏蔽贡献；
- 输出标准语义的原子量以及可求和的全局量；
- 对 fitting 配置、输出定义、模型序列化/反序列化、模型转换与推理接口保持一致。

若 DPA4 不适合或无法暴露上述基底，可用显式几何协变基（例如边向量与对称无迹外积）作为替代实现，但须将其文档化为 DPA4 专用协变 fitting，而不要声称它与现有 `rot_mat` 版原生 fitting 完全同构。

## LES 接入与梯度路径

每个原子的拟合头输出 `u_i`（LES 所需永久偶极）与 `alpha_i`，以及可选 `quad_i`。将这些量与电荷一起送入同一帧的 LES 调用：

$$
E_{\mathrm{LES}}
= \mathrm{LES}\!\left(
\{q_i,\mathbf{u}_i,\mathbf{Q}_i,\boldsymbol{\alpha}_i\}_i,
\mathbf{r},\mathbf{H}
\right).
$$

LES 返回的诱导偶极记为 $\boldsymbol{\mu}^{\mathrm{ind}}_i$。暴露给用户的总偶极定义为

$$
\boldsymbol{\mu}^{\mathrm{total}}_i
= \boldsymbol{\mu}^{\mathrm{perm}}_i
+ \boldsymbol{\mu}^{\mathrm{ind}}_i .
$$

实现应复用一次 DPA4 backbone 计算产生的特征供能量头、电荷头、偶极头和极化率头共同使用。确保 `u`、`alpha` 与 LES energy 之间没有 `detach()`、NumPy 转换或其他断图操作。训练模式下，计算力/virial时对坐标/应变求导必须保留高阶图，使力/virial损失还能反向传播到这些头的参数。

目标梯度链：

$$
\mathcal{L}_{E,F,V}
\longrightarrow
E_{\mathrm{total}},\mathbf{F},\mathbf{W}
\longrightarrow
E_{\mathrm{LES}}
\longrightarrow
\{q,\mathbf{u},\mathbf{Q},\boldsymbol{\alpha}\}
\longrightarrow
\text{各拟合头与 DPA4 描述符}.
$$

在 `alpha_net` 被关闭时，LES 不应接收极化率，诱导偶极应为零；永久偶极仍可正常输入 kernel。开关状态和拟合头权重必须随 checkpoint 与 portable serialization 保存。

## 监督数据与联合损失

### 直接张量标签（可选）

若数据提供逐原子或全局张量标签，保留 DeePMD 的文件名语义与分量顺序：

- 全局标签：`dipole`、`polarizability`，每帧分别为 3、9 个分量；
- 逐原子标签：`atomic_dipole`、`atomic_polarizability`，每原子分别为 3、9 个分量；
- 矩阵按 `XX XY XZ YX YY YZ ZX ZY ZZ` 展开。

原生张量损失的基本形式为

$$
\mathcal{L}_{\mathrm{tensor}}
= p_{\mathrm{global}}\,
\mathrm{MSE}\!\left(T^{\mathrm{pred}},T^{\mathrm{label}}\right)
+ p_{\mathrm{atomic}}\,
\mathrm{MSE}\!\left(T_i^{\mathrm{pred}},T_i^{\mathrm{label}}\right),
$$

局部损失必须排除 padding/虚拟原子。数据中极化率标签若代表体系总极化率，应与同一定义下的全局预测比较，不能误与单原子头输出比较。

标签定义需显式区分永久偶极与总偶极。如果数据标签是总偶极，预测侧应比较永久与 LES 诱导响应之和；如果标签是永久偶极，则只监督永久偶极头。两种定义不能混用。

### 联合目标

在需要直接标签监督时，训练目标应显式合并能量/力/virial 与可选张量损失：

$$
\mathcal{L}_{\mathrm{joint}}
= \mathcal{L}_{E,F,V}
+ \lambda_{\mu}\mathcal{L}_{\mu}
+ \lambda_{\alpha}\mathcal{L}_{\alpha}.
$$

需要扩展训练 loss factory、配置校验、数据 label requirements、日志/验证指标及 checkpoint 恢复，使该组合目标在训练与验证时完全一致。不要仅把 `loss.type` 改为 `tensor`：当前该配置不会自动保留 energy loss。

若训练集没有张量标签，允许设置 $\lambda_\mu=\lambda_\alpha=0$，只通过 LES 耦合后的能量、力和 virial 损失训练。此时需要检查头参数确实收到非零梯度；仅看到模型输出张量不代表该头受到训练。

## 配置建议

保留现有能量模型主结构，在 LES 配置块增加独立的原生风格张量头配置。名称应清晰区分永久偶极、极化率及可选四极矩；以下仅表示配置意图，最终 schema 需与现有 argcheck/配置约定一致：

```json
{
  "model": {
    "type": "dpa4_les",
    "descriptor": {"type": "dpa4"},
    "fitting_net": {"type": "dpa4_ener"},
    "long_range": {
      "multipole_net": {"max_order": 2},
      "tensor_fitting": {
        "dipole": {"enabled": true},
        "polarizability": {"enabled": true}
      },
      "reciprocal": {"method": "les"}
    }
  },
  "loss": {
    "type": "joint_ener_tensor",
    "pref_e": 1.0,
    "pref_f": 1.0,
    "pref_virial": 0.0,
    "pref_dipole": 0.0,
    "pref_polarizability": 0.0
  }
}
```

配置示例中的名称和字段为设计草案，不代表当前 DeePMD / 插件已支持。应继续遵循现有 LES 单位、边界、cell、mask 与 kernel 参数校验。当前插件文档中约定极化率单位为 `e² Å²/eV`；数据标签、输出缩放与 LES 接口之间必须采用一致单位并在输入/输出文档中注明。

## 推荐实现步骤

1. **定义语义与输出契约**：明确永久偶极、诱导偶极、总偶极、逐原子/全局极化率和单位；确定哪些头是可选项。
2. **实现 DPA4 张量特征接口**：在不改变现有标量描述符输出的情况下，提供经过正确旋转变换的张量等变读出输入；补齐 Torch 与 dpmodel 映射/序列化。
3. **实现 fitting 适配器**：按 DeePMD 原生 fitting 的类型选择、输出定义、元素筛选、原子标签/global 标签语义接入模型；检查极化率对称性及偶极/极化率旋转协变性。
4. **接入 LES**：将预测永久偶极和极化率传入 LES 多极 kernel，保持所有张量运算可微；分别输出 permanent、induced、total dipole 和 polarizability。
5. **接入联合监督（如需要）**：扩展训练 loss/data requirements，合并 tensor 与 E/F/V loss，并保证 checkpoint restart、EMA、验证和多任务路径兼容。
6. **完成导出与兼容性**：序列化头结构、参数、开关和版本；旧模型在未配置新头时行为不变；若 TorchScript/export/compile 不支持 LES 高阶图，明确报错，不得静默退化成 SR-only 输出。

## 验收测试

- **旋转协变**：随机旋转结构和晶胞，验证能量不变、偶极按向量旋转、极化率按二阶张量变换；四极矩（如启用）同样满足定义的变换规律。
- **张量结构**：极化率对称；mask / padding / 排除原子处理正确；全局张量与原子贡献聚合一致。
- **kernel 接口**：用相同的 `q/u/Q/alpha` 直接调用 LES，验证模型中 LES 能量/诱导偶极与直接 kernel 结果一致。
- **梯度**：分别对能量损失及力损失反向传播，确认偶极头、极化率头、电荷头和 DPA4 相关参数梯度有限且非零；关闭对应头时应无该头贡献。
- **力与 virial**：对包含拟合张量和 LES 的总能量做坐标及对称应变有限差分，核对力与 virial；确保 force-loss 的二阶反向传播可达全部头。
- **直接张量损失**：若实现标签监督，覆盖 global/atomic 标签、单帧/批次、padding mask 和缺失标签行为，并验证各 pref 为零时该损失项确实关闭。
- **回归与持久化**：旧配置输出保持不变；新模型 state dict、EMA checkpoint、portable serialize/deserialize 后预测一致。

## 相关实现参考

- DeePMD 原生张量拟合说明：`doc/model/train-fitting-tensor.md`
- 原生偶极 fitting：`deepmd/dpmodel/fitting/dipole_fitting.py`
- 原生极化率 fitting：`deepmd/dpmodel/fitting/polarizability_fitting.py`
- 原生张量损失：`deepmd/dpmodel/loss/tensor.py`
- DPA4 描述符：`deepmd/dpmodel/descriptor/dpa4.py`，特别是 `call_graph` 的输出契约
- DPA4-LES 当前模型集成：`../deepmd-dpa4-les/deepmd_dpa4_les/model.py`
- DPA4-LES 当前多极/极化率拟合：`../deepmd-dpa4-les/deepmd_dpa4_les/multipole.py`
- DPA4-LES 当前说明与物理约定：`../deepmd-dpa4-les/README.md`
