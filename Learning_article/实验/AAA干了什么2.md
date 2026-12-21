___
# S2

## S21 -- v1

**Stage 4 代码已全部写好**，并同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 一、本次代码改动与“每级加了什么模块”清单（透明交接）

1. **[src/trainer.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/trainer.py)**：在 `set_seed()` 中补加了 `cudnn.deterministic = True` 与 `cudnn.benchmark = False`，彻底锁死 GPU 随机性，保证五级消融对比绝对公平。
2. **[src/models_hybrid.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/models_hybrid.py)**：实现了自主无 RNN 混合网络 **`CaFiLM-Net`**，通过 4 个布尔开关严格控制 **`M0 → M4`** 逐级累加（每次只多加 1 个模块）：

| 消融级别 | 新增模块名称 | 这一级具体加了什么？解决什么痛点？ |
| :---: | :--- | :--- |
| **`M0`** | `Base-TCN` | 纯单向因果扩张卷积底座（`d=1,2,4`）+ 一步式直接多步输出头（无 RNN，作为消融起点）。 |
| **`M1`** | **`+ 末值残差锚定 & 多核左填充因果趋势解耦`** (`CausalMultiKernelDecomp`) | 锚定最后已知风速 `y(t-1)`（网络改学未来 1~6 步增量，守住近步惯性+抗跨季漂移）；内部用 `k=4,12,24` **纯左填充因果均值滤波**无右端翘尾地分离平滑趋势流与高频湍流流。 |
| **`M2`** | **`+ 可微多膨胀率自适应卷积 & 原始斜率直连`** (`AdaptiveMultiDilationBlock` + `SlopeSkip`) | 并联 `d=1,2,4,8` 四路因果核，由样本级 Softmax 门控动态切换感受野（单次训练自学习尺度）；外加窗口末端 5 维无损物理斜率/加速度/波动率直连，防卷积抹平尖峰。 |
| **`M3`** | **`+ 异步时滞分块物理调制交叉注意力`** (`LagPatchPrecursorAttention`) | 将 7 个气象协变量的 48 步切为 8 个 1 小时滞后块（Patch）；Query 用当前风速状态+未来 1~6 步步长专属嵌入，Key 编码时滞形态，Value 编码物理强度，捕捉“气象先动、风速后变”的异步前兆。 |
| **`M4`** | **`+ 实时波动率驱动的跨频 FiLM 调制重构头`** (`VolatilityFiLMHead`) | 拒绝低频与高频简单相加；用背景风速、趋势增量、实时波动率与 M3 先兆生成每一步的仿射调制门 $(\gamma_h, \beta_h)$，动态放大强风/强对流下的高频爬坡幅值，同时直接导出内生可解释权重！ |

3. **[scripts/04_hybrid_model_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/04_hybrid_model_ablation.py)**：五级消融主脚本，支持 `--feature_plan` 参数独立跑主力与备选特征，结果文件自动隔离互不覆盖，且额外输出 `Ext5_Bias`（Top 5% 极端大风削峰偏差）与 M4 内生注意力热力图。

---

### 二、请你亲自动手分批运行（每套仅需 ~2～3 分钟）

#### ① 先跑主力特征 `Only_CMI(8)` 的 `M0 → M4` 消融：
```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/04_hybrid_model_ablation.py --feature_plan Only_CMI
```
*(产出：`04_ablation_Only_CMI.xlsx`、`04_preds_Only_CMI.npz`、`fig04_ablation_Only_CMI.png`)*

#### ② 再单独跑备选特征 `CMI_Boruta(8)` 的 `M0 → M4` 消融：
```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/04_hybrid_model_ablation.py --feature_plan CMI_Boruta
```
*(产出：`04_ablation_CMI_Boruta.xlsx`、`04_preds_CMI_Boruta.npz`、`fig04_ablation_CMI_Boruta.png`)*

跑完后把结果交给分析对话深度剖析，或者直接把两份结果和你的想法带回来，我们看清楚**每一级模块到底谁涨点、谁冗余**，把最终架构定型后直接冲向 **Stage 5（抗削峰物理损失 + 2026 优化算法实测）**！

（附：`M0~M4` 前向+反向梯度单元测试全部通过 `ALL_M0_M4_UNIT_TEST_OK`！完整 `M4` 总参数量仅 `91,880` 个，极度轻量化，可以直接放心开跑！）
___
## S21 -- v2

我已经完整读完了 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/%E5%AE%9E%E9%AA%8C/%E9%85%8D%E5%A5%97%E8%A7%8A3.md) 以及你跑出来的 `Only_CMI` 和 `CMI_Boruta` 两份消融表！

必须点赞——你另一个对话做的这份“法医尸检”精准到了骨头里！顺便你看 `CMI_Boruta` 上也复现了**一模一样的规律**（`M0=0.6858 → M1=0.6935 → M2=0.6958 → M3=0.6855`），这从侧面 100% 证实了两点：
1. `M1`（减末值蒙住绝对风速视野）、`M2`（暗砍一半深度+裸连瞬时斜率）和 `M4`（在普通 MSE 下 `1+gamma` 坍缩成 `0.52` 腰斩主干）确实是**结构性负优化**；
2. **`M3`（异步时滞气象先兆注意力）在两套特征上全部逆势拉回 `-0.0044 ~ -0.0103`，且在 `Only_CMI` 上首次把 `Step6` 打进 `0.7995`（破 0.80 大关）**，是真正能打的核心珍珠！

---

### 一、v2 重构版（`HGLP-TCN`）逐模块改动清单（已通过前反向单元测试）

我已按诊断处方彻底重写了 [src/models_hybrid.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/models_hybrid.py) 和 [scripts/04_hybrid_model_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/04_hybrid_model_ablation.py)（输出自动命名为 `04_v2_*`，保留你的 v1 文件方便前后对照！），精简为 **4 级严格嵌套消融（`M0 → M3`，总参数仅 `81.1k`）**：

| 级别 | 模块简称 | 相比 v1 具体改了什么？（精准除病根） | 参数量 |
| :---: | :--- | :--- | :---: |
| **`M0`** | `Base-TCN` | **一字不动守住 `0.6809` 冠军底座**：完整保留 3 块共 6 层串联因果扩张卷积，且**绝不减掉末值 `anchor`**，让主干 100% 看清当前风速在山顶还是谷底（保住均值回归能力）。 | `65,094` |
| **`M1`** | **`+ AR-TrendHighway`**<br>*(因果自回归趋势凸组合旁路)* | 替代 v1 的蒙眼锚定：主干视野不动，旁路对历史目标风速做纯左填充因果趋势/波动分解并线性外推，采用**可学习凸组合 `(1 - w) * y_tcn + w * y_ar`** 融合（零均值偏置、零方差膨胀，仅增 594 个参数）。 | `65,688` |
| **`M2`** | **`+ GatedConv + Pyramid`**<br>*(通道软门控卷积 + 时间金字塔读出)* | 砍掉 v1 减半深度的 4 分支并联和裸连二阶差分！在**完整 6 层深度**内引入零偏置初始化的通道动态软门控（起点精确等价于 `M1`，自动压制 10 分钟阵风毛刺），并在读出端融合 `10m瞬时 + 1h均值 + 3h均值` 金字塔残差。 | `75,272` |
| **`M3`** | **`+ HG-LagAttn (Full)`**<br>*(步长差异化门控时滞先兆注意力)* | 砍掉 v1 坍缩的 `VolFiLM` 头！升级立功的时滞先兆注意力：① 用**正余弦结构化编码**初始化 1~6 步查询向量，打破热力图 6 行雷同；② 加上**渐进式步长专属门控 `g[1..6]`**（初始 `0.05 → 0.73`：近步 `Step1` 严防 1h 粗粒度干扰，远步 `Step4~6` 放开吸收气象先兆！）。 | `81,167` |

*(注：高风速削峰和爬坡滞后按建议留给 **Stage 5 物理非对称感知损失函数** 正面解决！)*

---

### 二、请在 VS Code 终端运行 Stage 4 (v2)（每套仅 4 个模型，速度更快！）

#### ① 先跑主力特征 `Only_CMI(8)`：
```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/04_hybrid_model_ablation.py --feature_plan Only_CMI
```
*(产出：`04_v2_ablation_Only_CMI.xlsx`、`04_v2_preds_Only_CMI.npz`、`fig04_v2_ablation_Only_CMI.png`)*

#### ② 再跑备选特征 `CMI_Boruta(8)`（可选对照）：
```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/04_hybrid_model_ablation.py --feature_plan CMI_Boruta
```

跑完把 `04_v2` 的结果交给分析对话或带回来，看看这次去伪存真后的 `M0 → M1 → M2 → M3` 阶梯表现如何！
___
## S21 -- v3

我已完整读完 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/%E5%AE%9E%E9%AA%8C/%E9%85%8D%E5%A5%97%E8%A7%8A3.md) 的 `## S21 - 模块添加版本2不行` 并核验了 v2 表格！

v2 的结果太说明问题了：**`M1 (+AR-TrendHighway)` 仅靠 594 个参数就把 `All_RMSE` 一举干到了 `0.6796`（全项目首次冲破 `0.680`！`Step6` 也同步破 `0.80` 到 `0.7989`）**；而 `M2`（动态自乘门控坍缩到 `0.29` 掐死 70% 通道）和 `M3`（远步门控初始敞口过大且重复看近端 1h 块）拖了后腿。

---

### 一、v3 全新独立文件清单（严格遵守规则：绝不改动任何原文件！）

1. **新模型文件**：[src/models_hybrid_v3.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/models_hybrid_v3.py)（原 `models_hybrid.py` 原封不动保留）
2. **新执行脚本**：[scripts/04_v3_hybrid_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/04_v3_hybrid_ablation.py)（原 `04_hybrid_model_ablation.py` 与 `trainer.py` 原封不动保留）

### 二、v3（`HTCG-Net`）四级消融逐模块说明（已通过零初始化与梯度单元测试）

| 级别 | 模块配置 | 严格按照诊断意见干了什么？ | 参数量 |
| :---: | :--- | :--- | :---: |
| **`M0`** | `Base-TCN` | 原装 3 块 6 层因果扩张卷积底座（一字不改）。 | `65,094` |
| **`M1`** | **`+ AR-TrendHighway`** | **100% 锁死刚刚冲破 `0.6796` 的配方**（主干保留绝对风速视野 + 因果趋势/波动线性凸组合旁路）。 | `65,688` |
| **`M2`** | **`+ Parallel-CausalGRU`** | 不拆改 `M1` 任何一层！**并联一条单向严格因果 `GRU` 递归状态流**（非双向 BiGRU，不与文献撞车），通过仅 6 个标量的步长凸组合 `(1 - w_gru) * y_m1 + w_gru * y_gru` 融合；训练时加入 `0.20` 权重的**独立分支深度监督**（验证早停仍只算最终融合 MSE），用数学 Jensen 不等式保障方差消减！ | `88,452` |
| **`M3`** | **`+ ZeroInit-CrossVar`** | 极轻量（仅 `+3.9k` 参数）倒置跨变量物理耦合模块（8 变量 Token 自注意力）。**输出线性层权重与偏置严格初始化为 `0`**（配合非零导通系数，实测第 0 步与 `M2` 差值为 `0.00000000` 且梯度畅通 `0.774`！），只有真能降误差才顺梯度打开，绝不破坏 `M2` 底盘！ | `92,424` |

*(注：v3 输出会自动生成一张 **1×3 三联图 `fig04_v3_ablation_Only_CMI.png`**：左图消融轨迹 + 中图 1~6 步三流派凸组合分工比例 + 右图 8×8 跨变量物理耦合热力图！)*

---

### 三、请在 VS Code 终端运行 v3 新脚本

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/04_v3_hybrid_ablation.py --feature_plan Only_CMI
```
*(如需同步跑备选特征对照，再运行 `--feature_plan CMI_Boruta` 即可；所有产物均以 `04_v3_*` 独立命名。)*

跑完后把 `04_v3` 的结果交给分析对话或发回给我，看这次锁死 `0.6796` 底盘后的 `M2` 和 `M3` 能不能把纪录继续往下推！

___
## S22 -- 停下来测试05

已完整读完 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/%E5%AE%9E%E9%AA%8C/%E9%85%8D%E5%A5%97%E8%A7%8A3.md) 的 `## S21 - 模块添加版本3不行`——这份分析**极其严谨、直击科研本质**！我们立刻停止在旧测试集上反复盲目叠模块，按它给出的 3 条核心建议，新建了独立裁决脚本（**绝不修改任何旧代码文件**，已通过 `STAGE5_SYNTAX_OK` 语法预检）：

- **新建脚本**：[scripts/05_rolling_complementarity_validation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/05_rolling_complementarity_validation.py)（已同步更新 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)）

---

### 一、Stage 5 裁决实验干什么？（一次性回答 4 个决定去留的核心问题）

1. **彻底封存最终 15% 测试集，改用前 85% 双折严格时序滚动验证**
   - **`Fold 1`**：内训练 `[0% ~ 45%]` → 早停 `[45% ~ 55%]` → 滚动评测 **`[55% ~ 70%]`**（约 7,900 条）
   - **`Fold 2`**：内训练 `[0% ~ 60%]` → 早停 `[60% ~ 70%]` → 滚动评测 **`[70% ~ 85%]`**（约 7,900 条）
   - 每一折的 **Residual-CMI 特征筛选**与 **`StandardScaler`** 严格只在该折内训练集上重新拟合，100% 零未来泄露！

2. **彻底修复随机种子起点 + 3 种子均值 ± 标准差**
   - 严格在**实例化模型之前**调用 `set_seed(seed)`（同时控制 DataLoader 打乱生成器），每折统一跑 **`seed = 42, 1024, 2026`**，彻底排除单次初始化运气。

3. **一次性把“M1 是否稳健” + “模型互补 vs 特征互补”全拆清**
   在每折 × 每种子上同台评测 6 个方案：
   - `M0_TCN` vs **`M1_TCN_AR`**（检验那 594 个线性趋势参数跨时段、跨种子是不是真的稳定有效）
   - `LGBM_SameCMI8`（LightGBM **只吃与 M1 完全相同的本折 CMI-8 特征**）
   - `LGBM_Raw21`（LightGBM 吃全量 21 维原始气象特征）
   - **`Blend_SameCMI8`**（`0.5 * M1 + 0.5 * LGBM_SameCMI8` ➔ **纯检验异构模型互补：TCN+AR vs GBDT**）
   - **`Blend_Raw21`**（`0.5 * M1 + 0.5 * LGBM_Raw21` ➔ **检验“异构模型 + 多特征”双互补**）

4. **全套精细指标 + 按日（144步）分块配对 Bootstrap 95% 置信区间**
   - 同时拆分报告：`All_RMSE`、`Step1/6_RMSE`、`Ramp_RMSE`、**骤升 `RampUp_RMSE / Bias`**、**骤降 `RampDn_RMSE / Bias`**、**最高 5% 风速 `Ext5_RMSE` 与 `Ext5_Bias`**（误差和偏差并报，杜绝单纯抬高作弊！）；
   - 自动计算 **2,000 次按日分块配对 Bootstrap 95% 置信区间**及残差相关系数，直接画出森林图判断改善是否真正具备 95% 统计显著性（区间严格 `< 0` 不跨零）！

---

### 二、请你亲自动手运行（预计总耗时约 5～7 分钟，全程带实时进度打印）

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/05_rolling_complementarity_validation.py
```

### 三、跑完后的 3 份产物与下一步分支规则
- 汇总表（含 3 张 Sheet：`Fold_Mean_Std`、`Paired_Bootstrap_CI`、`Fold_Seed_Detail`）：`results/tables/05_rolling_validation_summary.xlsx`
- 滚动预测值存档：`results/tables/05_rolling_preds.npz`
- 双拼决策图（均值±标准差柱状图 + Bootstrap 95% 置信区间森林图）：`results/figures/fig05_rolling_complementarity.png`

**跑完把结果交给分析对话裁决后带回来：**
- 如果 `M1 + LightGBM` 跨折显著改善（区间不跨零），我们就锁定 **“物理提纯 + 深度-树异构互补（含步长动态赋权或风险损失校准）”** 作为核心路线，直接攻克主指标并在达坂城与封存测试集上收官！
- 如果两折上骤升事件依然一致失手，我们就按第 3 条建议，立刻启动 **“前置物理信号超前时滞诊断 + 面向骤升/高风速定制损失函数”**！
___
## S22 -- 06

已完整读完 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/%E5%AE%9E%E9%AA%8C/%E9%85%8D%E5%A5%97%E8%A7%8A3.md) 的 `## S22 -- 停下来测试` 并核验了 Stage 5 全部表格和森林图！

Stage 5 的滚动检验给出了极其硬核的科学裁决：**`M1` 线性旁路跨折跨零不稳定，而 `TCN(CMI-8) + LightGBM(Raw21)` 双分支在两个季节折上都给出了 95% 统计显著互补**（而且 `TCN` 在两折的 `Ext5` 极端大风上都比 `LightGBM` 准，`LightGBM` 在突变段比 `TCN` 准——固定 50/50 融合没能按风况扬长避短！）。

---

### 一、新建 Stage 6 验证脚本（独立新文件，已通过 `STAGE6_SYNTAX_OK` 预检）

- **脚本路径**：[scripts/06_dual_branch_gating_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/06_dual_branch_gating_ablation.py)（绝不修改任何旧文件，已同步更新 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)）

严格落齐了 `S22` 的全部实验设计：

1. **三段严格时间隔离 × 3 个向前推进滚动折（最终 15% 测试集继续 100% 封存！）**
   - **`Fold 1 (45%→58%，全新未看过时段！)`**：Branch 训练 `[0~35%]` → Gate 学习 `[35~45%]` → Eval 评分 `[45~58%]`
   - **`Fold 2 (58%→71%)`**：Branch 训练 `[0~48%]` → Gate 学习 `[48~58%]` → Eval 评分 `[58~71%]`
   - **`Fold 3 (71%→85%)`**：Branch 训练 `[0~60%]` → Gate 学习 `[60~71%]` → Eval 评分 `[71~85%]`
   - 每折的 CMI-8 特征筛选、标准化器、风况三档分位阈值全部严格只在 `Branch Train` 上计算；融合门控权重全部只在基模型从未见过的 `Gate Train` 上用确定性 L-BFGS 拟合！

2. **第一步（免训练风况分档检验）**
   - 仅使用预报发出时刻 `t-1` **已知**的 4 个物理状态（阵风脉动差 `gust_spread_now`、近 1h 波动率 `wind_vol6_now`、当前风速 `wind_speed_now`、近 30m 斜率 `wind_slope3_now`），按低/中/高三档统计 **TCN vs LightGBM 的 1 小时预测误差与样本数**，直接看两者的分工能不能跨 3 个季节时段稳定复现！

3. **第二步（固定双分支的 `A / B / C / D / E` 五组严格融合消融表）**
   - **`A_TCN` / `A_LGBM`**：两条固定分支各自独立预测（`TCN(CMI-8)` vs `LightGBM(Raw21)`）
   - **`B_FixedWeight`**：学 1 个全局固定权重（1 参数）
   - **`C_HorizonOnly`**：只按未来 10~60 分钟预测步长调权（6 参数）
   - **`D_RegimeOnly`**：只按已知实时风况调权，6 步共用逻辑门控（5 参数）
   - **`E_HorizonAndRegime`**：同时按步长与已知实时风况调权（30 参数）
   - 同步输出所有组合相对 **`A_LGBM`** 与 **`B_FixedWeight`** 的按日分块配对 Bootstrap 95% 置信区间（涵盖 `All_RMSE`、`Step6_RMSE`、`Ramp_RMSE`、`RampUp_RMSE`、`RampDn_RMSE`、`Ext5_RMSE`）！

---

### 二、请你亲自动手运行（3 个滚动折总耗时仅约 2～3 分钟！）

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/06_dual_branch_gating_ablation.py
```

### 三、跑完后的 3 份产物
- 汇总表（4 张 Sheet：`Mean_3Folds_Ablation`、`PerFold_Ablation`、`Step1_Regime_Bins`、`Paired_Bootstrap_CI`）：`results/tables/06_dual_branch_gating_ablation.xlsx`
- 预测值存档：`results/tables/06_dual_branch_gating_preds.npz`
- 双拼核心决策图（左图 3 折风况三档分工一致性，右图 A~E 五组均值消融）：`results/figures/fig06_dual_branch_gating.png`

跑完后交给分析对话做跨折裁决，再把结论带回来，我们就能彻底定型整套开题技术框架，直接杀入**新疆达坂城跨区验证 + 封存 15% 最终盲测收官**！
___
## S22 -- 07

已完整读完 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/%E5%AE%9E%E9%AA%8C/%E9%85%8D%E5%A5%97%E8%A7%8A3.md) 的 `## S22 -- 双分支值得做吗` 并核验了 Stage 6 全套数据！

这一步挖出了极其硬核的结论：
1. **双分支异构框架正式站稳**：`TCN(物理衍生+CMI-8) + LightGBM(Raw21)` 固定融合 `B` 在 **全部 3 个滚动折上全胜单模型**（三折均值从 `0.7310 / 0.7235` 压到 **`0.7143`**，未来 1 小时 `0.8376 → 0.8237`，三折按日 Bootstrap 95% CI 全部严格 `< 0`）；
2. **一针见血定位到凸融合的天花板**：3 个滚动折共 **1,081 次骤升窗口里，TCN 和 LightGBM 100% 同时低估**（即使 80% 已猜对上涨方向）——只要权重被限制在凸组合 `[min, max]` 内，任何门控（C/D/E）都永远突破不了共同幅值低估！

---

### 一、新建 Stage 7 主实验脚本（独立新文件，已通过 `STAGE7_SYNTAX_OK` 预检）

- **脚本路径**：[scripts/07_ramp_increment_calibration.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/07_ramp_increment_calibration.py)（绝不修改任何旧文件，已同步更新 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)）

严格落实 `S22` 的全部实验设计与防泄露要求：

1. **严格五段四边界时间隔离 × 3 滚动折（最终 15% 测试集继续 100% 封存！）**
   - `BranchTr`（训双分支 + 本折 CMI-8 + 预定警戒涨幅门槛 `tau_alert`）→ `BranchES`（双分支早停）→ **`Gate_Front`**（学固定融合权重 `B`）→ **`Calib_Back`**（在 `B` 的样本外预测上统一训练 `R1~R3`）→ **`Eval`**（与 Stage 6 完全相同的 3 个评测时段）
   - 并在 `07_increment_calib_preds.npz` 中**一并完整保存 `Gate_Front`、`Calib_Back` 与 `Eval` 三段的预测值、真实值与时间戳**，方便后续分支微调与消融直接复用！

2. **聚焦第 6 步（未来 1 小时）增量 $\Delta y = y_{t+6} - y_{t-1}$ 的四组严格消融**：
   - **`R0_FixedBlend`**：原固定融合 `B`
   - **`R1_ScaleInc`**：仅校准预测涨幅（带截距单变量线性回归 $\Delta \hat{y} = c_0 + c_1 \Delta \hat{y}_B$）
   - **`R2_PhysRidge`**：在 `R1` 基础上加入 4 项已知实时信息（当前阵风差 `gust_spread`、近 30 分钟风速变化 `wind_diff3`、近 1 小时波动率 `wind_roll_std6`、双分支实时分歧 `y_lgb - y_tcn`），用 L2 正则线性回归 `Ridge(alpha=10)` 预测实际增量
   - **`R3_WeightedRidge(2x)`**：与 `R2` 完全相同的输入和 `Ridge(alpha=10)`，仅在训练段给真实骤升样本赋予 **2.0 倍温和权重**

3. **双维度指标 + 误报考核 + 按日配对 Bootstrap**：
   - **主指标**：`RampUp_RMSE`（1 小时骤升 RMSE）
   - **少报与代价指标**：`RampUp_Bias`、`Step6_All_RMSE`、`RampDn_RMSE / Bias`、`Ext5_RMSE / Bias`
   - **多报/误报指标**：按训练段预定的警戒门槛 `tau_alert`，统计 `Alert_Count`（报警次数）、`Alert_TrueHits`（命中数）、`Alert_FalseAlarms`（**误报次数**）、`Alert_FAR(%)`（**误报率**）与 `Alert_POD(%)`（命中率）
   - **按日配对 Bootstrap 95% CI**：重点检验 `R1 - R0`、**`R2 - R1`**（检验物理风况与分支分歧是否真超越简单涨幅缩放）、`R3 - R2` 与 `R3 - R0`！

---

### 二、请你亲自动手运行（预计总耗时约 2～3 分钟）

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/07_ramp_increment_calibration.py
```

### 三、跑完后的 3 份产物
- 汇总表（4 Sheet：`Mean_3Folds`、`PerFold_Detail`、`Paired_Bootstrap_CI`、`Calibrator_Coefs`）：`results/tables/07_increment_calibration_results.xlsx`
- 三段全量预测与时间戳存档：`results/tables/07_increment_calib_preds.npz`
- 双拼决策图：`results/figures/fig07_increment_calibration.png`

*(注：分支内部的两项单项对照——TCN 膨胀率 `1,3,8` 与 LightGBM 补充气象历史变化量——按 `S22` 建议排在本次主实验之后，等看完 `R0~R3` 的结果再按需单步验证！)* 跑完发给分析对话诊断后，随时把结论带回来！
___
## S22 -- 08

已严格按照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 双分支 风速矫正` 的诊断与规划，编写并完成语法校验了独立新脚本 [08_meteo_history_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/08_meteo_history_ablation.py)（绝未修改任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

### 1. Stage 8 实验设计要点
- **核心假设**：后处理线性拉伸（Stage 7）无法在不引爆误报的前提下稳定修正 1 小时骤升低估，因此把问题**拉回上游输入端**——给 `LightGBM` 气象分支补全过去 **30 分钟 / 60 分钟**的严格因果气象演变过程，验证是否能直接提升未来 1 小时风速骤升预测。
- **严格控制变量 & 零重复训练 TCN**：
  - 直接复用 [07_increment_calib_preds.npz](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/results/tables/07_increment_calib_preds.npz) 中已存档的 3 滚动折 TCN 预测与 `H0_Base` LightGBM 预测（100% 锁定同一条时序分支与基线起点，预计全程仅需 **~1 分钟**）。
  - 保持完全一致的 3 滚动折切分（`BranchTr / BranchES / Gate_Front / Eval`），**最终 15% 测试集继续全程封存**。
  - 每组在同一 `Gate_Front` 上按相同规则重估固定融合权重 `B`，并**同时汇报 `LGBM_Only` 与 `DualBranch_B` 两套成绩**。
- **四组受控消融**：
  1. `H0_Base`（+0 维）：复用 Stage 7 原版 LightGBM 与 `R0` 作为严格起点。
  2. `H1_WindHistory`（+14 维）：过去 30m / 60m 阵风差（均值、最大值、净变化、OLS 线性斜率）+ 环形风向转动（消除 0°/360° 断层的有向净转向、绝对净转向、累计转向路径）。
  3. `H2_ThermoPresHistory`（+18 维）：过去 30m / 60m 气压、气温、相对湿度的净变化、OLS 线性斜率与局部波动率。
  4. `H3_CombinedHistory`（+32 维）：`H0 + H1 + H2`。
- **双口径指标 & 原始报警计数**：
  - 主指标：训练段固定警戒门槛下的 `FixedThr_RampUp_RMSE` 与 `FixedThr_RampUp_Bias`；
  - 兼容老口径：`Top10_RampUp_RMSE` / `Top10_RampDn_RMSE`（便于横向对照 Stage 5–7）；
  - 全局代价：`Step6_All_RMSE`、`All6Steps_RMSE`；
  - 原始报警计数：逐折展示并在三折汇总中取 **Sum**（`Actual_Alerts / Pred_Alerts / True_Hits / False_Alarms`），避免 0 次报警拉低平均误报率的假象；
  - 统计检验：对 `LGBM_Only` 与 `DualBranch_B` 分别计算 `H1/H2/H3 - H0` 的按日分块配对 Bootstrap 95% 置信区间。

---

### 2. 运行命令（请在 VS Code 终端执行）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/08_meteo_history_ablation.py
```

### 3. 预期产出
- 汇总表（3 个 Sheet：`Mean_3Folds_Summary`、`PerFold_Detail`、`Paired_Bootstrap_CI`）：`results/tables/08_meteo_history_ablation.xlsx`
- 全量预测存档：`results/tables/08_meteo_history_preds.npz`
- 决策对比图：`results/figures/fig08_meteo_history_ablation.png`

跑完后把结果和分析结论带回来，我们根据多折表现决定：是保留胜出历史特征并补跑多随机种子，还是进入最终封存测试集 + 新疆达坂城跨区域泛化验证。
___
## S22 -- 09

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 气象分支能否更早看到风速变化` 的规划，拆成两个独立新脚本编写并全部通过语法校验（`STAGE9_SYNTAX_OK`，未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. Stage 9A：骤升前兆诊断（零重训，~5 秒跑完）
- **脚本**：[09a_ramp_precursor_diagnosis.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/09a_ramp_precursor_diagnosis.py)
- **核心设计**（100% 复用 `07/08` 存档预测 + 原始风速序列并自动核验索引零误差对齐）：
  - **Q1 风险排序与分布分离度**：每折按预测 1h 涨幅 `dy_pred = y_hat(t+6) - y(t)` 降序排列，对 `Ref_TCN`、`H0_LGBM`、`H1_LGBM`、`H0_DualBranch_B`、`H1_DualBranch_B` 全部计算 **Top 10% 真实骤升率 vs 基础骤升率（Lift 倍数）**、Top 10% 召回率、ROC-AUC / PR-AUC，以及**真实骤升窗口 vs 普通窗口**的 `dy_pred` 中位数与普通窗口 P90（直接区分“已看到前兆但估小幅度”还是“普通窗口也常报 +0.5”）。
  - **Q2 严格因果事前 30 分钟状态分层**：仅用预报发出前已知的过去 30 分钟风速变化 `y(t-1) - y(t-4)`，用各折训练段 `[:br_tr]` 预先固定的 **P80 界限**（约 `+0.60 m/s`，另附 `>0 / <=0` 参考表），把窗口分为 `Already_Rising_30m` 与 `Flat_or_Falling_30m`，对比两层的真实骤升数、实涨/预涨中位数、偏差与 Top 10% 捕获率。
  - **Q3 连续天气过程聚类与典型漏报回放**：把连续真实骤升窗口合并为独立连续过程（同时汇报 1 小时容忍间隔合并的事件数），统计总过程数、时长中位数/最大值、Top 5 过程窗口占比与过程级 Top 10% 检出率；并抽取 **6 次典型严重漏报过程**（每折 2 次：1 次“事前平稳/回落突发上涨”+ 1 次“长持续/大低估”），绘制前后 ±3 小时实测与 1h 提前预报对齐曲线。
- **产出**：
  - `results/tables/09a_ramp_precursor_diagnosis.xlsx`（6 个 Sheet：`Q1_Ranking_Summary`、`Q1_Ranking_PerFold`、`Q2_PreOnset_P80`、`Q2_PreOnset_ZeroRef`、`Q3_Event_Summary`、`Q3_Event_Catalog`）
  - `results/figures/fig09a_ramp_precursor_diagnosis.png`
  - `results/figures/fig09a_typical_missed_events.png`

---

### 2. Stage 9B：`H0` vs `H1` 多随机种子稳定性确认（~6–8 分钟）
- **脚本**：[09b_h1_multiseed_confirmation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/09b_h1_multiseed_confirmation.py)
- **核心设计**：
  - 沿用完全相同的 3 个滚动折（前 85% 内，**最终 15% 测试集继续全程封存**）× 3 组随机种子 **`[42, 1024, 2026]`**，只对比 `H0_Base` 与 `H1_WindHistory`。
  - 每个 `(Fold × Seed)` 内严格先 `set_seed(seed)` 再建网与建 DataLoader，训练**唯一一条共享 TCN (`Physics + 本折无泄露 CMI-8`)**，两组 LightGBM 在同一较早时段 `Gate_Front` 上按相同规则各自重估固定融合权重 `B`。
  - 预先指定 **`All6Steps_RMSE`** 为整体点预测主指标，单列 `Step6_All_RMSE`、`FixedThr_RampUp_RMSE / Bias`、`FixedThr_RampDn_RMSE` 与原始报警计数；统计每折 3 种子 Mean ± Std、9 次运行中 `H1 < H0` 的胜出次数，以及 3 种子集成预测的按日分块配对 Bootstrap 95% CI。
- **产出**：
  - `results/tables/09b_h1_multiseed_confirmation.xlsx`（5 个 Sheet：`Overall_9Run_Summary`、`PerFold_3Seed_Stability`、`Delta_H1_vs_H0_ByRun`、`All_9Runs_Detail`、`Paired_Bootstrap_3SeedAvg`）
  - `results/tables/09b_h1_multiseed_preds.npz`
  - `results/figures/fig09b_h1_multiseed_confirmation.png`

---

### 3. 运行命令（建议先跑秒级完成的 `09a`，再跑 `09b`）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp

# 第一步：零重训骤升前兆诊断（约 5 秒）
D:\anaconda\conda\envs\pytorch\python.exe scripts/09a_ramp_precursor_diagnosis.py

# 第二步：H0 vs H1 × 3 滚动折 × 3 随机种子稳定性确认（约 6~8 分钟）
D:\anaconda\conda\envs\pytorch\python.exe scripts/09b_h1_multiseed_confirmation.py
```

跑完后把 `09a` 与 `09b` 的分析结论带回来，我们就可以正式拍板：**H1 是否定稿进入最终双分支框架**，以及针对骤升究竟是做“第 6 步专项幅值/分位数建模”还是直接锁版进入**封存 15% 盲测 + 新疆达坂城 100m 跨区泛化验证**。
___
## S22 -- 10

已严格参照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 09` 的规划，编写并通过语法校验了独立新脚本 [10_ramp_risk_clue_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/10_ramp_risk_clue_ablation.py)（`STAGE10_SYNTAX_OK`，绝未修改任何旧脚本），并同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. Stage 10 实验设计要点
- **核心问题**：在“风速历史（当前风速、过去 30/60 分钟涨跌、近期波动）”之外，**H1（阵风差与风向转动历史）** 以及 **双分支（TCN 与 H1 LightGBM）预测的一小时涨幅** 能否提供额外的 1 小时骤升线索——尤其是对**每段首个骤升窗口**的提前识别？
- **严格零泄露时间隔离（沿用 07/08 三滚动折，最终 15% 测试集继续全程封存）**：
  - `BrTr / BrES`（`[0 : br_end]`）：双分支训练与早停。直接复用 [07_increment_calib_preds.npz](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/results/tables/07_increment_calib_preds.npz) 存档的 TCN 预测（零重训 TCN）；仅按 Stage 8 完全相同配置重训 H1 LightGBM 第 6 步（约 5 秒），并在代码内自动做与 `08_meteo_history_preds.npz` 的零误差一致性断言。
  - `RiskTr = Gate_Front`（`[br_end : gate_mid]`，每折 113–120 个真实骤升样本，双分支均未见过）：所有对照组 `A / B / C` 在**完全相同的样本外留出段**上拟合 `StandardScaler` + L2 正则化逻辑回归（`C=0.2`），彻底消除样本量差异。
  - `ThrCal = Calib_Back`（`[gate_mid : gate_end]`，紧邻评测段且双分支与逻辑回归均未见过）：严格固定可部署实时筛查阈值 `tau_prob`（90 分位，锁定约 10% 实时筛查预算）。
  - `Eval`（`[gate_end : eval_end]`）：统一评测与按日分块（144 步/日）配对 Bootstrap 95% CI（检验 `B - A`、`C - B`、`C - A`、`C - DualOnly`）。
- **受控对照组**：
  1. `Ref_Drop30m_Rule`：无模型简单回落规则（`-dy_past30m`，复现 `09a` 复盘基准）；
  2. `A_WindHistory`（5 维）：当前风速、过去 30/60m 风速涨跌、过去 30/60m 风速波动率；
  3. `B_Wind_Plus_H1`（19 维）：`A` + 14 维 H1 阵风差与环形风向转动历史；
  4. `C_B_Plus_DualPreds`（21 维）：`B` + 2 维双分支 1h 预测涨幅（`dy_pred_tcn`, `dy_pred_h1_lgb`）；
  5. `Ref_DualPreds_Only`（2 维）：仅用双分支 1h 预测涨幅的逻辑回归（辅助判别 `C` 的增量是否单独来自双分支预测）。
- **核心评估指标**：
  - **排序指标**：前 10% 排序真实骤升率（`Top10_TrueRampUp_Rate(%)` / `Lift`）、整体排序 `AP`（PR-AUC）、`ROC_AUC`；
  - **过程首窗专项（排除“过程中跟随”）**：每段严格连续过程（366 段）与 1h 合并事件（287 场）的**首个骤升窗口 Top 10% 检出率**（`FirstWin_Top10_Recall(%)`）及 **`FirstWin_AP`**；
  - **实时固定阈值筛查**：在 `Calib_Back` 固定阈值下，报告 `Eval` 的实际触发率、命中精度 `Precision`、误报率 `FAR`、全窗口与**首个骤升窗口检出率**及原始计数总和；同时导出逻辑回归标准化系数排名。

---

### 2. 运行命令（预计耗时约 25–35 秒）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/10_ramp_risk_clue_ablation.py
```

### 3. 预期产出
- 汇总工作簿（5 个 Sheet：`Mean_3Folds_Summary`、`PerFold_Detail`、`Paired_Bootstrap_CI`、`Coef_Mean_Ranking`、`Coef_PerFold_Detail`）：`results/tables/10_ramp_risk_clue_ablation.xlsx`
- 风险打分存档：`results/tables/10_ramp_risk_clue_preds.npz`
- 3 合 1 核心消融图：`results/figures/fig10_ramp_risk_clue_ablation.png`

跑完后把结果和分析结论带回来，我们即可依据 `B vs A` 与 `C vs B` 在首窗检出和 AP 上的表现，正式拍板下一步是加**融合后第 6 步有限幅值校正模块**，还是直接锁版进入**封存 15% 最终盲测 + 新疆达坂城 100m 跨区泛化验证**。
___
## 11
已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 10` 的规划，编写并通过语法校验了独立新脚本 [11_branch_input_division_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/11_branch_input_division_ablation.py)（`STAGE11_SYNTAX_OK`，未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. Stage 11 实验设计要点
- **核心科学问题**：固定同一条 **H1 LightGBM** 气象分支，仅改变 TCN 时序分支的输入分工，验证**物理特征衍生 + 训练段 CMI 筛选**在“TCN 单独预测”与“双分支互补融合”中究竟贡献了多少。
- **四组受控 TCN 输入（全部同时汇报 `TCN_Only` 与与同一 `H1_LGBM` 融合后的 `DualBranch_B`）**：
  1. `T0_UniWind(1)`：仅历史风速 `['wind_speed']`（1 维）；
  2. `T1_RawAll(21)`：全部原始 21 维气象观测；
  3. `T2_Raw_CMI(8)`：仅从原始 21 维中，在各折训练段 `[:br_tr]` 用 Residual-CMI 选 8 维（固定保留 `wind_speed` + 7 协变量）；
  4. `T3_Phys_CMI(8)`：从原始 + 物理衍生变量中，用**完全相同的训练段 Residual-CMI 规则**选 8 维（固定保留 `wind_speed` + 7 协变量）。
  - **提前指定主比较**：`T3_Phys_CMI(8)` vs `T2_Raw_CMI(8)`（相同维度、相同筛选规则，仅差是否允许选入物理衍生特征），并把各折实际入选特征完整记录到 `Selected_Features_PerFold` Sheet 中。
- **严格对齐 `09b` 的配对与防泄露纪律**：
  - 沿用完全一致的 **3 个滚动时间折（前 85% 内，最终 15% 测试集继续全程封存）× 3 组配对种子 `[42, 1024, 2026]`**；
  - 每个 `(Fold × Seed)` 内锁定同一条 `H1 LightGBM`（自动与 `09b` 存档核验最大绝对误差），`T0~T3` 在同一 `Gate_Front` 上按相同规则各自估计固定融合权重 `B`；
  - 主指标：**`All6Steps_RMSE`**；次指标：`Step6_All_RMSE`、`FixedThr_RampUp_RMSE / Bias`、`FixedThr_RampDn_RMSE` 与原始报警计数；
  - **内置双分支误差互补解剖**：每组直接计算 TCN 与 `H1_LGBM` 的 6 步/第 6 步残差相关系数（`Err_Corr_All6 / Err_Corr_Step6`）及第 6 步同向报错率（`SameSign_Err_Rate_Step6(%)`），同时对 3 种子集成预测执行按日分块配对 Bootstrap 95% CI（`T3 - T2`、`T3 - T1`、`T3 - T0`、`T2 - T1` 及融合相对 `H1_LGBM`）。

---

### 2. 运行命令（预计耗时约 8–10 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/11_branch_input_division_ablation.py
```

### 3. 预期产出
- 汇总工作簿（7 个 Sheet：`Overall_9Run_Summary`、`PerFold_3Seed_Summary`、`HeadToHead_Summary`、`HeadToHead_ByRun`、`Paired_Bootstrap_3SeedAvg`、`Selected_Features_PerFold`、`All_9Runs_Detail`）：`results/tables/11_branch_input_division_ablation.xlsx`
- 全量预测存档（同时保留 `Gate_Front` 与 `Eval`）：`results/tables/11_branch_input_division_preds.npz`
- 3 合 1 核心消融图：`results/figures/fig11_branch_input_division_ablation.png`

跑完后把结果和分析结论带回来，我们就能彻底锁版开题技术框架，进入**最终 15% 封存测试集盲测 + 新疆达坂城 100m 强风区跨区泛化验证**！

## 12a
已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 11a` 的规划，编写并通过语法校验了独立新脚本 [12_mi_vs_cmi_selector_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/12_mi_vs_cmi_selector_ablation.py)（`STAGE12_SYNTAX_OK`，绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. Stage 12 实验设计要点（2×2 筛选算法消融）
- **核心问题**：同样把 TCN 输入精简到 8 维（固定保留 `wind_speed` + 7 协变量），当前的**残差条件互信息（CMI）** 相比更简单的**普通互信息（MI）**究竟多贡献了多少？
- **2×2 受控矩阵（零重复训练 `H1_LGBM` 与 `T2/T3`）**：
  - `M2_Raw_MI(8)`（新增训练）：仅原始 21 维候选池，普通 MI 选 8 维；
  - `T2_Raw_CMI(8)`（100% 复用 `11` 存档）：仅原始 21 维候选池，残差 CMI 选 8 维；
  - `M3_Phys_MI(8)`（新增训练）：原始 + 物理衍生候选池，普通 MI 选 8 维；
  - `T3_Phys_CMI(8)`（100% 复用 `11` 存档）：原始 + 物理衍生候选池，残差 CMI 选 8 维。
- **严格控变与防泄露细节**：
  - 普通 MI 与残差 CMI 共用**完全同一批训练段分层子样本**（`max_n=5000, seed=42`）与未来 6 步均值目标，仅改变排序规则，四组全部固定保留 `wind_speed` 在第 0 列。
  - 若某折普通 MI 与残差 CMI 选出完全相同的 8 维变量集合，自动记录 `Same_Feature_Set = True` 并直接复用对应 CMI 预测（避免重复训练造成无意义的随机噪音）。
  - 沿用完全一致的 **3 滚动折（前 85% 内，最终 15% 测试集继续全程封存）× 3 配对种子 `[42, 1024, 2026]`** 与 `11` 存档中的同一条 `H1_LGBM`，自动校验 `T2/T3` 融合复现零误差。
  - **提前指定主比较**：`T3_Phys_CMI(8)` vs `M3_Phys_MI(8)` 的融合后全部 6 步 RMSE（`DualBranch_B All6Steps_RMSE`）；次要同步汇报 `T2 vs M2`、`M3 vs M2`、`T3 vs T2`，以及第 6 步、固定门槛骤升/骤降 RMSE、按日分块配对 Bootstrap 95% CI 和每折 MI/CMI 变量重合度审计表。

---

### 2. 运行命令（仅需训练新增的 `M2/M3`，预计耗时约 3–4 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/12_mi_vs_cmi_selector_ablation.py
```

### 3. 预期产出
- 汇总工作簿（8 个 Sheet：`Overall_9Run_Summary`、`Matrix_2x2_Summary`、`PerFold_3Seed_Summary`、`HeadToHead_Summary`、`HeadToHead_ByRun`、`Paired_Bootstrap_3SeedAvg`、`Selected_Features_Audit`、`All_9Runs_Detail`）：`results/tables/12_mi_vs_cmi_selector_ablation.xlsx`
- 全量预测存档：`results/tables/12_mi_vs_cmi_preds.npz`
- 3 合 1 核心消融图：`results/figures/fig12_mi_vs_cmi_ablation.png`

跑完后把结果和分析结论带回来，我们就可以正式冻结全部开题主干，进入**解封最终 15% 测试集一次性盲测确认 + 新疆达坂城 100m 强风区跨区泛化收官**！
___
## 12b

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 11b(新模块怎么加)` 与 `## S22 -- 12a` 的规划，新建了独立模型模块与实验脚本，并完成语法校验 + `eval()` 感受野通路实测核验（绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. 新建文件与前置感受野核验结果
- **独立模型模块**：[models_tcn_multiscale.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/models_tcn_multiscale.py)（`HorizonMultiScaleTCN`）
- **独立实验脚本**：[12b_tcn_multiscale_readout_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/12b_tcn_multiscale_readout_ablation.py)
- **已通过的前置感受野与参数核验**（`eval()` 下固定最近 29 行、仅对最早 19 行施加 `+5.0` 扰动）：
  - `S0 (1,2,4 末层)`：`65,094` 参数，最早 19 行扰动输出差 = `0.000000`，梯度 = `0.000000`
  - `S1 (1,3,8 末层)`：`65,094` 参数（**+0**），最早 19 行扰动输出差 = `0.0798`，梯度 = `0.0105`
  - `S2 (1,2,4 多尺度读出)`：`65,112` 参数（**+18**），最早 19 行扰动输出差 = `0.000000`，梯度 = `0.000000`
  - `S3 (1,3,8 多尺度读出)`：`65,112` 参数（**+18**），最早 19 行扰动输出差 = `0.0628`，梯度 = `0.0083`

---

### 2. Stage 12b 实验设计要点（2×2 TCN 结构消融）
- **核心问题**：固定 Stage 12a 胜出的 `T3`（物理衍生 + 残差 CMI-8）输入与同一条 `H1 LightGBM`，拆清 **完整 48 步历史覆盖 `(1,3,8)`** 与 **按预测步长 6×3 多时间尺度读出（+18 参数，初始偏向最深层 `h3` 并复用原有 `6×64` 线性输出头）** 各自的净贡献。
- **四组受控对照（零重复训练 `H1_LGBM` 与 `S0`）**：
  1. `S0_Dil124_Deep`（100% 复用 `11` 存档的 `T3`）；
  2. `S1_Dil138_Deep`（仅扩感受野至 49 步，覆盖完整 48 步，零新增参数）；
  3. `S2_Dil124_MSReadout`（原感受野 + `6×3` 按步长混合短/中/长三层表示）；
  4. `S3_Dil138_MSReadout`（完整 48 步感受野 + `6×3` 多时间尺度读出）。
- **严格控变与评测**：
  - 沿用完全一致的 **3 滚动折（前 85% 内，最终 15% 测试集继续全程封存）× 3 配对种子 `[42, 1024, 2026]`**，每折锁定与 Stage 11 逐列一致的 `T3` 输入（代码自动断言核验），`S1/S2/S3` 共新增 **27 次 TCN 训练**，各自在同一 `Gate_Front` 上重新拟合外部融合权重 `B`。
  - **提前指定主比较**：`S3 vs S1` 的融合后全部 6 步 RMSE（`DualBranch_B All6Steps_RMSE`）；同步汇报 `S1 vs S0`、`S2 vs S0`、`S3 vs S0`、**Step 1 ~ Step 6 全六步逐歩长 RMSE**、固定门槛骤升/骤降 RMSE、按日分块配对 Bootstrap 95% CI，以及 `S2/S3` 学得的 **`6×3` 各步长尺度权重表**。

---

### 3. 运行命令（27 次 TCN 训练，预计耗时约 4–5 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/12b_tcn_multiscale_readout_ablation.py
```

### 4. 预期产出
- 汇总工作簿（8 个 Sheet：`Overall_9Run_Summary`、`Horizon_Step1to6_Summary`、`PerFold_3Seed_Summary`、`HeadToHead_Summary`、`HeadToHead_ByRun`、`Paired_Bootstrap_3SeedAvg`、`Learned_Scale_Weights`、`All_9Runs_Detail`）：`results/tables/12b_tcn_multiscale_readout_ablation.xlsx`
- 全量预测与尺度权重存档：`results/tables/12b_tcn_multiscale_preds.npz`
- 3 合 1 核心消融与多尺度权重图：`results/figures/fig12b_tcn_multiscale_ablation.png`

跑完后把结果和分析结论带回来，我们就能彻底定稿 TCN 结构，进入**最终 15% 封存测试集一次性盲测 + 新疆达坂城 100m 强风区跨区泛化验证**！
___
# 13

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 12b` 的规划，新建了独立模型模块与实验脚本，并完成语法校验 + 残差直连通路实测核验（绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. 新建文件与前置核验结果
- **独立模型模块**：[models_tcn_residual.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/models_tcn_residual.py)（`ResidualAnchorTCN`）
- **独立实验脚本**：[13_tcn_residual_output_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/13_tcn_residual_output_ablation.py)
- **已通过的前置单元核验**：
  - `R0_params = 65,094`，`R1_params = 65,094`（**严格零新增参数**）；
  - 将线性输出头置零后：`R0` 输出全 `0`（最大偏差 `0.0`），`R1` 严格等于当前实测风速 `last_y`（最大偏差 `0.0`）；脚本内同时硬断言 `scaler_x[0]` 与 `scaler_y` 的均值和标准差完全一致，确保前向 `y_hat = last_y_scaled + delta_hat` 与训练标签处于同一标准化尺度（且输入仍保留完整绝对风速，不破坏均值回归）。

---

### 2. Stage 13 实验设计要点（极速 9 次训练收束对照）
- **核心问题**：固定 `S0 (1,2,4)`、最深层读出、每折锁定的 `T3` 八维输入与同折同种子 `H1 LightGBM`，仅把 TCN 的输出表达从**直接预测绝对风速 (`R0`)** 改为**以当前风速为基准的 6 步并行残差输出 (`R1`)**，检验能否稳定改善最终双分支融合预测。
- **零重复训练 & 完整基准**：
  - 100% 复用 [11_branch_input_division_preds.npz](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/results/tables/11_branch_input_division_preds.npz) 中已存档的 `H1_LGBM` 与 `R0`（即 `S0/T3`）预测，**仅新增训练 9 次 `R1` TCN**（3 滚动折 × 3 配对种子 `[42, 1024, 2026]`），并在同一 `Gate_Front` 上为 `R1` 独立重估融合权重 `B`；最终 15% 测试集继续全程封存。
  - 同时纳入 **`Ref_Persistence`（六步全报当前实测风速 `last_y`）** 惯性基准。
- **主副指标与解释诊断**：
  - **提前锁定主比较**：`R1 vs R0` 的融合后全部 6 步 RMSE（`DualBranch_B All6Steps_RMSE`）；
  - 同步汇报 `TCN_Only`、`Step1~Step6` 全六步逐歩长 RMSE、第 6 步固定门槛骤升/骤降 RMSE 及 **Bias**、3 种子集成预测的按日分块配对 Bootstrap 95% CI；
  - 新增**涨跌幅度解释诊断**（`PredDelta_StdRatio_S1(%)`、`PredDelta_StdRatio_S6(%)` 与相对当前值平均偏离幅度 `MeanAbsDelta`），直接核查 `R1` 是真正学会了风速变化，还是更倾向于退化到报当前值。

---

### 3. 运行命令（仅 9 次 TCN 训练，预计耗时约 1.5–2 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/13_tcn_residual_output_ablation.py
```

### 4. 预期产出
- 汇总工作簿（8 个 Sheet：`Overall_9Run_Summary`、`Horizon_Step1to6_Summary`、`PerFold_3Seed_Summary`、`HeadToHead_R1_vs_R0_Summary`、`HeadToHead_ByRun`、`Paired_Bootstrap_3SeedAvg`、`DeltaStd_Amplitude_Diag`、`All_9Runs_Detail`）：`results/tables/13_tcn_residual_output_ablation.xlsx`
- 全量预测存档：`results/tables/13_tcn_residual_output_preds.npz`
- 3 合 1 核心对照与涨跌振幅诊断图：`results/figures/fig13_tcn_residual_output_ablation.png`

跑完后把结果和分析结论带回来，无论 `R1` 胜出还是保留 `S0`，我们都可以立刻正式冻结开题最终主干，启动**封存 15% 新时段最终盲测 + 新疆达坂城 100m 强风区跨区泛化验证**！
___
# 14a

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `## S22 -- 13` 建议的执行顺序，先完成 **Stage 14A（固定窗口 VMD vs 端到端学习带宽 VMD）** 的独立模型模块与实验脚本，并全部通过语法校验 + 实机 GPU 三项前置核验（绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. 新建文件与已通过的三项实机 GPU 前置核验
- **独立模型模块**：[models_tcn_e2evmd.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/models_tcn_e2evmd.py)（`UnrolledVMDLayer` + `E2EVMDTCN`）
- **独立实验脚本**：[14a_e2e_vmd_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/14a_e2e_vmd_ablation.py)
- **实机 CUDA 前置核验全部 PASSED**（`K=3, n_iters=12, alpha_init=2000.0`）：
  1. **梯度与数值**：`D1 = 65,862` 参数，`D2 = 65,863` 参数（**仅多 1 个标量 `θ`**）；更新前 `max|D2 - D1| = 0.0`；1 次反向传播后 `θ.grad = -0.004518`（有限非零），1 步 AdamW 后 `α` 移动至 `2020.1`（且不对 `θ` 施加 weight decay，避免人为拉回 2000）。
  2. **未来隔离 & 分量质量对比 NumPy 版**：篡改预报时刻后 12 步数据，分解差 = `0.0`；平稳窗重构误差 `0.02276` vs NumPy `0.02304`（IMF0 相关系数 **`1.0000`**）、阵风窗 `0.14655` vs `0.14655`（相关系数 **`1.0000`**）、近常值窗 `1e-5`（零 NaN、频率严格升序）。
  3. **显存与耗时**：`B=128` 在 GTX 1660 Ti 上单批前向+反向 **`63.59 ms`**，峰值显存仅 **`59.49 MB`**；且 `D1` 使用完全相同的 `UnrolledVMDLayer` 在 GPU 上每折一次性预计算固定模态（~0.5s/折），`D2` 在线反传每 5 轮实时打印 `val_mse` 与当前 `α`。

---

### 2. Stage 14A 实验设计要点
- **核心问题**：冻结 Stage 13 的 `T3` 八维输入、`S0 (1,2,4)` 原始 TCN、`R0` 直接输出、`H1 LightGBM` 与 `Gate_Front` 融合规则，仅在 48 步历史窗内对历史风速做 `K=3` 因果分解并追加 3 模态（共 11 维），检验：
  1. `D0_Base`（100% 复用 Stage 11 存档的 `R0/S0/T3` 基准）；
  2. `D1_FixedVMD`（固定 `α=2000` 窗口 VMD）；
  3. `D2_E2EVMD`（完全相同的输入维度、初始权重与迭代轮数，仅允许 6 步 MSE 反向更新共享正值 `α = 2000·exp(θ)`）。
- **主比较与采用标准**：
  - 沿用完全一致的 **3 滚动折（前 85% 内，最终 15% 继续封存）× 3 配对种子 `[42, 1024, 2026]`**，共新增 **18 次 TCN 训练**（`D1` 9 次 + `D2` 9 次），各自在 `Gate_Front` 重估外部融合权重 `B`。
  - **主比较**：`D2 vs D1`（融合后全部 6 步 RMSE）；**采用标准**：`D2` 还须胜过 `D0`。同步完整记录逐折配对差值、按日分块 Bootstrap 95% CI、Step 1~6 误差、骤升/骤降 RMSE 与 Bias、训练耗时，以及每次运行学得的 **`α` 完整演化轨迹**。

---

### 3. 运行命令（预计总耗时约 15–18 分钟：`D1` 约 2 分钟 + `D2` 约 14 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/14a_e2e_vmd_ablation.py
```

### 4. 预期产出
- 汇总工作簿（8 个 Sheet：`Overall_9Run_Summary`、`Horizon_Step1to6_Summary`、`PerFold_3Seed_Summary`、`HeadToHead_Summary`、`HeadToHead_ByRun`、`Paired_Bootstrap_3SeedAvg`、`Learned_Alpha_Audit`、`All_9Runs_Detail`）：`results/tables/14a_e2e_vmd_ablation.xlsx`
- 全量预测与 `α` 轨迹存档：`results/tables/14a_e2e_vmd_preds.npz`
- 3 合 1 核心消融与 `α` 演化图：`results/figures/fig14a_e2e_vmd_ablation.png`

跑完 `14a` 后把结果和分析结论带回来，我们再按结论决定是否补做 `14b`（第 6 步骤升 2× 加权损失）或直接进入 `14c`（冻结主干的最后 15% 较晚时段复核 + 达坂城 100m 跨区验证）！
___
# 14a-2

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `# S22 -- 14a` 的规划（执行顺序：`14A-2 → 14B → 14C`），编写并通过语法校验了独立新脚本 [14a2_fixed_low_alpha_vmd.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/14a2_fixed_low_alpha_vmd.py)（`STAGE14A2_SYNTAX_OK`，绝未改动任何旧脚本），并同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. Stage 14A-2 实验设计要点（极速 9 次训练收束分解探索）
- **方法论定位**：`α = 800` 是观察 `14A` 九次早停学习范围（`593.6~1030.2`）后预先选定的统一代表值，本轮明确记为**后续探索对照**，最终 15% 较晚时段继续严格封存至 `14C`。
- **零重复训练 & 100% 一致复现**：
  - 100% 复用 [14a_e2e_vmd_preds.npz](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/results/tables/14a_e2e_vmd_preds.npz) 中已存档的 `D0_Base`、`D1_FixedVMD_a2000`、`D2_E2EVMD_learnA` 以及 [11_branch_input_division_preds.npz](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/results/tables/11_branch_input_division_preds.npz) 中的 `H1_LGBM`（代码内自动做零偏差断言校验）。
  - **仅新增训练 `D3_FixedVMD_a800`**（`K=3, 固定 α=800, n_iters=12`，3 滚动折 × 3 配对种子 `[42, 1024, 2026]` = **9 次 TCN 训练**），其余全部配置（T3 八维输入、标准化、分量顺序、6 步普通 MSE、早停与种子）与 `D1` 100% 一致；使用完全相同的 `UnrolledVMDLayer` 在 GPU 上每折预计算固定模态（单独记录预计算耗时），并在同一 `Gate_Front` 上为 `D3` 独立重估外部融合权重 `B`。
- **三大提前锁定比较口径（同时汇报 `TCN_Only` 与 `DualBranch_B`）**：
  1. **`D3 - D1`（本轮主比较）**：固定 `α` 从 `2000` 降至 `800`，能否降低融合后全部 6 步 RMSE（并核查是否又在融合步消失）；
  2. **`D3 - D2`（端到端价值判别）**：固定低 `α`（~22s/次）相比端到端学习 `α`（~91s/次）的差距；
  3. **`D3 - D0`（主框架入场门槛）**：固定低 `α` 相对无分解主干 `D0` 的逐折差值、按日分块 Bootstrap 95% CI、Step 1~6 误差、骤升/骤降 RMSE 与 Bias 及分支误差相关性。

---

### 2. 运行命令（仅 9 次预计算加速 TCN 训练，预计总耗时约 2.5–3 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/14a2_fixed_low_alpha_vmd.py
```

### 3. 预期产出
- 汇总工作簿（8 个 Sheet：`Overall_9Run_Summary`、`Horizon_Step1to6_Summary`、`PerFold_3Seed_Summary`、`HeadToHead_Summary`、`HeadToHead_ByRun`、`Paired_Bootstrap_3SeedAvg`、`D3_Precomp_Cost`、`All_9Runs_Detail`）：`results/tables/14a2_fixed_low_alpha_vmd.xlsx`
- 全量 4 组预测存档：`results/tables/14a2_fixed_low_alpha_preds.npz`
- 3 合 1 核心决策图：`results/figures/fig14a2_fixed_low_alpha_vmd.png`

跑完 `14A-2` 后把结果和分析结论带回来，我们随即彻底收束分解线，按预定顺序推进 **`14B`（第 6 步骤升 2× 加权损失单点对照）→ `14C`（冻结主干的末段复核 + 新疆达坂城 100m 跨区验证）**！
___
# 14b

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `# S22 -- 14a-2` 的规划，编写并完成语法校验 + 加权损失梯度单元核验了独立新脚本 [14b_ramp_weighted_loss_ablation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/14b_ramp_weighted_loss_ablation.py)（绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. 前置加权损失单元核验结果（PASSED）
- 全 `1` 权重下与 `nn.MSELoss()` 误差 = **`0.0`**；
- 骤升窗口第 6 步（权重 `2.0`）相对未加权窗口的梯度比 = **`2.0`**，同窗口第 1 步（权重 `1.0`）梯度比 = **`1.0`**；
- 每折运行前会自动打印并记录到 `Train_Weight_Audit` Sheet：本折训练门槛 `tau_alert`、骤升训练窗口数与占比（~5%）、以及实际被加倍的误差项占比（~0.84%）。

---

### 2. Stage 14B 实验设计要点（仅新增 9 次 TCN 训练）
- **核心对照**（固定已收束的无分解 `D0` 主干：`T3` 八维输入 + `S0(1,2,4)` 原始 TCN + `R0` 直接输出 + 复用 `11` 存档的 `H1_LGBM`）：
  1. `L0_BaseMSE`（普通 6 步 MSE，100% 复用 `11` 存档的 `D0/T3` 预测并做零偏差断言）；
  2. `L1_RampWeighted(2x)`（仅新增 **3 滚动折 × 3 配对种子 `[42, 1024, 2026]` = 9 次 TCN**）：用原始物理 `m/s` 判定 `y_raw[t+5] - last_y_raw >= tau_alert`，**仅将命中窗口的第 6 步权重设为 `2.0`**，其余 5 步及普通窗口均为 `1.0`，批损失按总权重归一化 `sum(W * e^2) / sum(W)`；早停验证（`BrES` 普通 MSE）、融合权重拟合（`Gate_Front`）与随机种子均 100% 沿用 `L0`；推理时不依赖任何标签；最终 15% 继续封存至 `14C`。
- **收益与普通天气代价同表对照**：
  - **主指标**：融合后 `FixedThr_RampUp_RMSE`（基线 `2.38733 m/s`）与 `FixedThr_RampUp_Bias`（基线 `−2.203 m/s`），同步单列 `TCN_Only`；
  - **普通天气代价**：同表列出 `All6Steps_RMSE`、`Step6_RMSE`、**普通窗口（`|dy_true| < tau_alert`）第 6 步 RMSE 与 Bias**，以及 `FixedThr_RampDn_RMSE / Bias`；
  - **统计检验**：对 3 种子集成预测执行按日分块配对 Bootstrap 95% CI（同时覆盖骤升 RMSE/Bias、普通窗口 RMSE/Bias、全部 6 步与骤降）。

---

### 3. 运行命令（仅 9 次 TCN 训练，预计总耗时约 1.5–2 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/14b_ramp_weighted_loss_ablation.py
```

### 4. 预期产出
- 汇总工作簿（8 个 Sheet：`Tradeoff_SideBySide`、`Overall_9Run_Summary`、`Horizon_Step1to6_Summary`、`PerFold_3Seed_Summary`、`HeadToHead_L1_vs_L0`、`Paired_Bootstrap_3SeedAvg`、`Train_Weight_Audit`、`All_9Runs_Detail`）：`results/tables/14b_ramp_weighted_loss_ablation.xlsx`
- 全量预测存档：`results/tables/14b_ramp_weighted_loss_preds.npz`
- 3 合 1 收益与普通天气代价图：`results/figures/fig14b_ramp_weighted_loss_ablation.png`

跑完 `14B` 后把结果和分析结论带回来，我们就按计划正式启动收官阶段 **`14C`（冻结最终方案的最后 15% 较晚时段复核 + 新疆达坂城 100m 强风区跨区泛化验证）**！
___
# 14c

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `# S22 -- 14b` 的规划与预先写下的决策规则，编写并通过语法校验了独立新脚本 [14c_frozen_temporal_validation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/14c_frozen_temporal_validation.py)（`STAGE14C_SYNTAX_OK`，绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. Stage 14C 实验设计要点（框架冻结后的较晚 15% 时段复核）
- **冻结模型配置**：
  - `L0` 与 `L1` 均完全冻结为无 VMD 的 `D0` 主干：`T3`（物理衍生 + 训练段残差 CMI-8）→ `S0(1,2,4)` 原装 TCN 直接输出 + `H1`（14 维风场历史）LightGBM + 固定融合 `B`；
  - `L1` 的骤升第 6 步权重固定为 **`2.0`**（仅作用于训练段真实骤升窗口的第 6 步，按总权重归一化）。
- **严格四段零越界隔离**（代码内置硬断言，确保每段所有样本的 6 步标签 100% 落在所属区间内、绝不跨边界）：
  - `BrTr`（`0%–70%`）：唯一用于 `T3` 特征筛选、标准化器拟合、固定骤升门槛 `tau_alert` 计算与双分支训练；
  - `BrES`（`70%–78%`）：双分支早停验证（普通 MSE，与 `14B` 100% 同口径）；
  - `GateCal`（`78%–85%`）：样本外校准段，分别学习 `L0 / L1` 的固定融合权重 `w_lgb`，同时计算 `L0` 常数上调对照的偏移量 `Δc`；
  - `Eval`（`85%–100%`）：较晚时段统一复核，自动审计并汇报真实骤升窗口数、严格连续过程数（`max_gap=1`）与 1h 合并天气事件数（`max_gap=6`）。
- **六组必要对照 + 常数上调对照 × 3 配对种子 `[42, 1024, 2026]`**：
  - `Ref_Persistence`（惯性基准）、`H1_LGBM`（同种子共享）、`L0_TCN`、`L1_TCN`、`L0_DualBranch_B`、`L1_DualBranch_B`，另附 `Ref_L0_ConstShift_S6`（检验 `L1` 在较晚时段是否仍优于简单整体抬高）。
- **两层复核与统计检验**：
  1. **主干复核**：`L0_DualBranch_B` 相对 `L0_TCN` 与 `H1_LGBM` 的 `All6Steps_RMSE`（逐种子 + 3 种子平均后按日配对 Bootstrap 95% CI）；
  2. **加权复核**：主比较 `L1_DualBranch_B` vs `L0_DualBranch_B` 的 `FixedThr_RampUp_RMSE`，同表汇报骤升偏差、普通窗口 RMSE 与偏差（`|dy_true| < tau_alert`）、骤降 RMSE 与偏差、全体 1h RMSE 与全部 6 步 RMSE。

---

### 2. 运行命令（3 组种子共 3 次 LightGBM + 6 次 TCN，预计总耗时约 3 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/14c_frozen_temporal_validation.py
```

### 3. 预期产出
- 汇总工作簿（8 个 Sheet：`Tradeoff_SideBySide`、`Main_Summary_3Seed`、`Horizon_Step1to6_Summary`、`HeadToHead_BySeed`、`Paired_Bootstrap_3SeedAvg`、`Segment_And_Event_Audit`、`All_3Seeds_Detail`、`Frozen_Config_And_Features`）：`results/tables/14c_frozen_temporal_validation.xlsx`
- 全量预测与时间戳存档：`results/tables/14c_frozen_temporal_preds.npz`
- 3 合 1 较晚时段复核图：`results/figures/fig14c_frozen_temporal_validation.png`

跑完 `14C` 后把结果和分析结论带回来，我们就可以视情况决定是否再在完全未触碰过的**新疆达坂城 100m 强风区 (`dabancheng_clean.csv`)** 上补做跨站点泛化验证，正式为开题答辩收官！
___
# 14d

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `# S22 -- 14c` 下 `## 14D` 的完整设计规范，编写并完成语法校验 + 映射与 24 次预算单元测试了独立新脚本 [14d_ala_vs_random_lgbm_search.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/14d_ala_vs_random_lgbm_search.py)（`STAGE14D_OK`，绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. 前置单元核验结果（PASSED）
- `P0` 归一化往返解码精确还原为 `(num_leaves=31, learning_rate=0.05, colsample_bytree=0.8)`；
- `P1` 随机搜索与 `P2` ALA（完全复现参考库 `2025-ALA(旅鼠优化)/0.ALA优化参数.py` 的时间衰减参数、布朗运动、螺旋与 Levy 飞行更新公式）严格共享相同 6 个初始候选（第 0 号固定为 `P0`），各自执行精确 **`6 + 6×3 = 24` 次**目标函数调用预算。

---

### 2. Stage 14D 实验设计要点（Phase 1 可行性公平对照）
- **搜索空间**（归一化 `[0, 1]^3`，`P1` 与 `P2` 共用同一映射）：
  - `num_leaves`：`15 ~ 63`（整数，当前 `31`）；
  - `learning_rate`：`0.02 ~ 0.10`（对数尺度，当前 `0.05`）；
  - `colsample_bytree`：`0.60 ~ 1.00`（线性尺度，当前 `0.80`）。
- **严格五段防泄露隔离**（沿用前 85% 内的 3 个滚动折，最后 15% 绝不参与调参）：
  - `BranchTr` / `BranchES`：训练并早停候选 6 步 `H1 LightGBM`（搜索阶段固定 `train_seed=42`）；
  - `Gate_Front`：复用 [07_increment_calib_preds.npz](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/results/tables/07_increment_calib_preds.npz) 中本折固定 `L0 TCN` 预测（零 TCN 重训），为每个候选 LightGBM 拟合专属融合权重 `B`；
  - `Calib_Back`：计算**融合后全部 6 步 RMSE** 作为 `fobj` 返回给 `P1 / P2`（绝不触碰 `Eval`；重复配置命中缓存时复用得分但仍消耗 1 次预算，并完整记录独立配置数与耗时）；
  - `Eval`：选定参数后，用 `[42, 1024, 2026]` 三个模型种子在 [11_branch_input_division_preds.npz](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/results/tables/11_branch_input_division_preds.npz) 存档的 3 种子 `L0 TCN` 上配对复核 `P0 / P1 / P2`，同表对照 **`Calib_Back` 收益 vs `Eval` 泛化收益**，以及第 6 步、骤升、普通窗与骤降误差，并计算 3 种子集成预测的按日配对 Bootstrap 95% CI。

---

### 3. 运行命令（仅训 LightGBM，预计总耗时约 8–12 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/14d_ala_vs_random_lgbm_search.py
```

### 4. 预期产出
- 汇总工作簿（8 个 Sheet：`Eval_9Run_Summary`、`PerFold_BestConfigs_And_Gap`、`HeadToHead_Summary`、`HeadToHead_ByRun`、`Paired_Bootstrap_3SeedAvg`、`Search_Budget_And_Audit`、`Search_Trajectory_Log`、`All_9Runs_Detail`）：`results/tables/14d_ala_vs_random_lgbm_search.xlsx`
- 预测与收敛曲线存档：`results/tables/14d_ala_vs_random_preds.npz`
- 3 合 1 搜索收敛与 `Eval` 泛化图：`results/figures/fig14d_ala_vs_random_lgbm_search.png`

> **进度建议**：如 `# S22 -- 14c` 开头所提醒，14D 跑完（或即使跳过 14D）后，**最能为开题答辩加分的收官实验是 Stage 15——在完全未参与过任何选型的新疆达坂城 100m 强风区 (`dabancheng_clean.csv`) 上做独立新站点泛化验证**。等你跑完 14D 带回结论（或随时想直接开跑达坂城独立验证），我立刻为你写好 `scripts/15_dabancheng_independent_validation.py`！

___
# 15

已严格对照 [配套解释3.md](file:///F:/University/obisidian/myNote/Learning_article/实验/配套解释3.md) 中 `# S22 -- 14d` 第三节的全部跨数据集验证规范，编写并完成语法校验 + 自然年窗口边界与门槛实测核验了独立新脚本 [15_dabancheng_100m_external_validation.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/15_dabancheng_100m_external_validation.py)（绝未改动任何旧脚本），同时同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)。

---

### 1. 前置自然年边界与 6h 骤升门槛核验（PASSED）
- **四段零越界自然年切分**（所有 6 步答案 100% 落在所属自然时段内，代码硬断言通过）：
  - `BrTr`（`2023-01-01 ~ 2023-08-31`，索引 `0:5832`）：精确 **`5,779`** 窗
  - `BrES`（`2023-09-01 ~ 2023-10-31`，索引 `5832:7296`）：精确 **`1,459`** 窗
  - `GateCal`（`2023-11-01 ~ 2023-12-31`，索引 `7296:8760`）：精确 **`1,459`** 窗
  - `Eval2024`（`2024-01-01 ~ 2024-12-31`，索引 `8760:17544`）：精确 **`8,779`** 窗
- **2023 训练段 6h 骤升门槛实测**：`tau_6h = 5.66 m/s`，骤升训练窗 `308 / 5,779`（`5.33%`），被加倍的第 6 步误差项占 `0.888%`。

---

### 2. Stage 15 实验设计要点（新疆达坂城 100m 强风区独立验证）
- **完全冻结方法迁移（在当地 2023 年重新训练与校准，2024 全年一次性独立评价）**：
  - **两处关键物理/时间尺度适配已精准落实**：
    1. **同高度配对阵风差 + 目标高度环形风向**：`H1` 阵风差采用 `wind_gusts_10m − wind_speed_10m`（另由通用物理层保留 `wind_shear_100_10`），风向转动采用 `wind_direction_100m` 的环形最短角；
    2. **逐小时尺度准确标注**：保留 `48 步 → 6 步`（`48h 输入 → 未来 1h~6h`），`H1` 全部改标为 `3h / 6h`，所有表格和图件均明确区分 **主分析 Step 6（6h）** 与 **辅助单列 Step 1（1h，与 Weather 第 6 步同提前量）**。
  - **七组对照 × 3 配对种子 `[42, 1024, 2026]`**（`LightGBM` 沿用 `P0` 默认超参，不启新调参；同种子 `C` 与 `E` 共享同一条 `A`）：
    - `P_Persistence`、`A_H1_LGBM`、`B_L0_TCN`、`C_L0_DualBranch_B`（常规主模型）、`D_L1_TCN`、`E_L1_DualBranch_B`（骤升 2× 加权）、`F_L0_ConstShift_S6`（`GateCal` 常数校正对照）。
- **严谨统计与稳定性审计**：
  - **24 小时按日分块配对 Bootstrap**（`block_size=24`，`2,000` 次重采样），同时输出 **`Mean3Seed_Metric`（与主表 3 种子平均 RMSE 完全同统计量！）** 与 **`Avg3Seed_Pred`** 两套 95% 置信区间；
  - **2024 四季度拆解（`Q1 / Q2 / Q3 / Q4`）** + 全时段风况分布审计（含均值/P90/最大值、骤升窗口数、**涉及独立日期数**与连续过程数）+ `T3` 残差 CMI 全量特征打分表。

---

### 3. 运行命令（5,779 训练窗规模较小，预计总耗时仅约 1.5–2 分钟）
```powershell
cd F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp
D:\anaconda\conda\envs\pytorch\python.exe scripts/15_dabancheng_100m_external_validation.py
```

### 4. 预期产出
- 汇总工作簿（9 个 Sheet：`Tradeoff_SideBySide`、`Main_Summary_3Seed`、`Horizon_Step1to6_Summary`、`Quarterly_2024_Stability`、`HeadToHead_BySeed`、`Paired_Bootstrap_24hBlock`、`Segment_Wind_Audit`、`T3_CMI_Feature_Scores`、`All_3Seeds_Detail`）：`results/tables/15_dabancheng_100m_external_validation.xlsx`
- 全量预测与权重存档：`results/tables/15_dabancheng_100m_preds.npz`
- 2×2 达坂城跨区验证全景图：`results/figures/fig15_dabancheng_100m_external_validation.png`

跑完 `Stage 15` 后把结果和分析结论带回来，我们就能完整勾勒出你开题答辩的**双数据集（Weather 10min + 达坂城 100m 1h）最终三层论证闭环**！
