___
开题前做技术框架初步验证，ai生成的实验代码每一步干了什么
___
# S0

## S01-下载数据集,下载可能要用的库
### 1. 已创建的统一实验目录结构

位置：`F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp`（你可以直接在 VS Code 中打开这个文件夹）

```text
wind_speed_exp/
├── data/
│   ├── raw/          # 原始数据（已下载，后续绝不直接修改原文件，保证可复现）
│   │   ├── weather.csv                   (7.24 MB)
│   │   └── dabancheng_era5_2023_2024.csv (1.53 MB)
│   └── processed/    # 后续存放清洗与特征工程后的数据
├── scripts/
│   └── download_datasets.py   # 本次下载脚本（所有下载地址与参数均公开可查）
├── configs/          # 后续存放实验配置文件（改参数一键跑模型）
├── src/              # 后续存放封装好的数据加载、模型与训练代码
└── results/
    ├── figures/      # 论文/开题高清图表
    └── tables/       # 实验指标对比 Excel 表格
```

- 下载脚本：[download_datasets.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/download_datasets.py)
- 执行环境：`D:\anaconda\conda\envs\pytorch\python.exe`

---

### 2. 两份数据集的首次体检报告（附一个真实排雷发现！）

#### ① 主数据集：[weather.csv](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/data/raw/weather.csv)
- **下载来源**：HuggingFace THUML 官方 Time-Series-Library 仓库（德国 Max-Planck 气象站 2020 全年数据）
- **规模**：`52,696 行 × 22 列`（10 分钟级，2020-01-01 00:10 ～ 2021-01-01 00:00，21 维气象特征）
- **缺失值**：0 个 `NaN`
- **🚨 体检抓到一个关键“暗坑”（很好的科研第一课！）**：
  - 目标列 `wv (m/s)`（平均风速）中藏着 **1 个传感器故障值 `-9999.0`**！
  - 就这 1 个异常点，直接把整列风速的标准差 `std` 从正常的约 `1.5` 拉爆到了 **`43.597`**！
  - 如果不体检直接做 Z-score 标准化和训练，神经网络的梯度会直接炸掉、测试指标全废。我们在 Day 1 预处理脚本中会专门处理掉它（用前值/线性插值修复，且同样在开题报告的“数据质量清洗”里写出来，非常加分）。
  - 另外，原始列名中 `SWDR (W/m²)` 和 `PAR` 的单位带有特殊编码字符，清洗时我们也会顺手统一成标准英文列名。

#### ② 跨区验证数据集：[dabancheng_era5_2023_2024.csv](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/data/raw/dabancheng_era5_2023_2024.csv)
- **下载来源**：Open-Meteo Archive API（ECMWF ERA5 再分析气象数据，坐标 `43.35°N, 88.31°E` 新疆乌鲁木齐达坂城风区，已统一指定风速单位 `m/s` 与北京时间 `Asia/Shanghai`）
- **规模**：`17,544 行 × 16 列`（1 小时级，2023-01-01 ～ 2024-12-31 完整两年，15 维气象特征）
- **缺失值 & 异常负值**：**全为 0**，非常干净！
- **风速特征**：100m 轮毂高度风速 `wind_speed_100m` 均值 **6.53 m/s**、最大 **27.50 m/s**、标准差 **4.29 m/s**——风速动态范围大、波动强，非常适合检验模型在真实强风区的泛化能力！

[[配套解释1]]  s01

---

## S02-数据清洗
### 一、先看懂你要跑的脚本干了什么

脚本位置：[01_eda_and_clean.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/01_eda_and_clean.py)

[[配套解释1]]

---

### 二、请你亲自动手操作（VS Code 实操步骤）

1. **在 VS Code 中打开实验文件夹**：
   - 菜单栏 `文件 (File)` → `打开文件夹 (Open Folder)` → 选择 `F:\University\LAB\DEEP_LEARNING\06_article\wind_speed_exp`。
2. **打开终端**：
   - 在 VS Code 中按快捷键 ``Ctrl + ` ``（数字 1 左边的波浪号键）打开底部终端。
3. **运行第一步数据清洗脚本**（以下两种方式任选其一）：
   - **方式 A（如果你终端已配置好 conda）**：
```powershell
     conda activate pytorch
     python scripts/01_eda_and_clean.py
```
   - **方式 B（如果 `conda activate` 提示找不到命令，直接用指定环境的 Python 解释器运行，100% 稳）**：
```powershell
     D:\anaconda\conda\envs\pytorch\python.exe scripts/01_eda_and_clean.py
```

![[干了什么-1795839370765.webp]]
![[干了什么-1795839395314.webp]]

---

### 三、跑完后请做这 2 件事，再把结果发给我

1. **亲自看一眼成果**：
   - 看看终端打印出来的“修复异常值明细”和“数据集统计与分布漂移体检表”；
   - 在 VS Code 左侧文件树里，点开 `results/figures/fig01_eda_wind_overview.png` 看看两份风速数据的波形、分布和自相关曲线。
2. **把结果反馈给我**：
   - 直接把**终端输出文字复制粘贴回复我**（也可以顺便说说你看了图之后对这两份风速数据最直观的感受，或者代码里有哪一行没看懂）。

确认第一步完全跑通、看懂之后，我们再一起动手处理 `numpy` 版本并进入第二步基线诊断！
___
## S03

Stage 1 全部 4 个产物（`weather_clean.csv`、`dabancheng_clean.csv`、`01_eda_summary.xlsx`、`fig01_eda_wind_overview.png`）已核验齐全！我也已把你的 Stage 1 核心结论同步更新到了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)，并将 [02_run_baselines.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/02_run_baselines.py) 升级加入了 **“全 21 维气象特征 vs 单变量风速(1维)”诊断对照组**（共 10 组实验，且会自动保存 `.npz` 预测存档方便后续深度解剖）。

---

### ▶ Stage 2 执行步骤（请你在 VS Code 终端亲自动手）

#### 第 1 步：修复 PyTorch 与 NumPy 2.0 兼容性冲突（约 15 秒）

#### 第 2 步：运行全梯队基线与特征诊断脚本（预计耗时 2～4 分钟）
```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/02_run_baselines.py
```

---

### ▶ 跑完后的交接方式
1. 把以下产物交给你的**分析对话**做深度诊断：
   - 终端打印的 10 组基线总表（或 `results/tables/02_day1_baselines_weather.xlsx`）
   - 诊断图：`results/figures/fig02_day1_baseline_diagnosis.png`
   - （如需深挖某类误差，也可让分析对话直接读 `results/tables/02_day1_preds_weather.npz`）
1. 拿到**分析对话总结的 Stage 2 真实误差病灶与“单变量 vs 全特征”结论**后，直接发回给我，我们立刻按病灶启动 **Stage 3（对症下药验证创新点 1）**！


![[干了什么-1795852943723.webp]]
![[干了什么-1795852961450.webp]]
___

# S0.5

已为你写好补测脚本 [02b_diag_uni_extra.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/02b_diag_uni_extra.py)（同时已更新 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)）。

脚本会在完全一致的划分和训练配置下补跑 `TCN_Uni` 与 `LSTM_Uni`，并自动把结果合并进原有的 `02_day1_baselines_weather.xlsx` 和 `.npz` 存档，最后打印出五模型**“全 21 维 vs 单变量 1 维”成对对比表**。

### ▶ 请在 VS Code 终端运行（约 30 秒）

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/02b_diag_uni_extra.py
```

![[干了什么-1795863850509.webp]]
___
# S1

## S11 - 物理特征衍生 + 特征筛选算法

**Step 3A 代码已全部写好**，并同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)：

- 核心封装模块：[src/feature_engineering.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/feature_engineering.py)
  - 构造通用风场物理衍生特征（风向 `sin/cos`、风矢量、阵风脉动差、风速/气压/气温严格因果差分、日周期），并将学长 `ref` 库的 **4 套特征筛选算法**（`Dcor`、`mRMR+RFECV`、`CMI+Boruta`、`TreeSHAP+MultiSURF`）改造成**严格仅限前 70% 训练集、面向未来风速与爬坡预测的防泄露版本**。
- 执行脚本：[scripts/03a_feature_selection_arena.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/03a_feature_selection_arena.py)
  - 自动把 `PhysAll`（全衍生不筛选）与上述 **4 套算法筛出的 Top-8 子集**，分别喂给 `BiGRU`、`TCN`、`iTransformer`（共 15 组 GPU 实测），与 Stage 2 的 `Raw(21)`、`Uni(1)` 及 `LightGBM(0.6923)` 同表 PK！

---

### ▶ 请在 VS Code 终端运行 Step 3A（预计总耗时 4～6 分钟）

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/03a_feature_selection_arena.py
```

---

### ▶ 跑完后的交接方式
运行完成后会生成 4 个核心产物：
1. `results/tables/03a_feature_ranking_arena.xlsx`（4 套算法给所有物理特征的打分明细）
2. `results/tables/03a_feature_arena_results.xlsx`（3 大深度模型 × 7 种特征方案的完整成绩单）
3. `results/tables/03a_selected_features.json`（胜出特征子集清单，供 Step 3B / Step 4 直接调用）
4. `results/figures/fig03a_feature_selection_arena.png`（特征得分热力图 + 三模型 RMSE 擂台对比图）

跑完后你可以直接把上述结果交给**分析对话**深度剖析，或者直接回来告诉我“跑完了，帮我看 Step 3A 结果”，我们立刻锁定最强特征模块，进入 **Step 3B（无泄露信号分解 vs 泄露对比实验）**！

（附：刚刚同步做的两个脚本语法预检已通过 `SYNTAX_OK`，可以直接放心运行！）

![[干了什么-1795866934463.webp]]
![[干了什么-1795867528359.webp]]
___
## S12 - 上面算法拆开试试

已写好 03a_plus_feature_recombine.py 并已在 `pytorch` 环境下启动 GPU 运行（预计约 3～5 分钟，跑完后我会自动汇总完整结果向你汇报）。

**Step 3A-Plus 跑完啦，直接刷新了全场历史最高纪录！** 🎉

所有产物已保存（可直接交给分析对话细看）：

- 汇总表：03a_plus_recombine_results.xlsx
- 特征清单：03a_plus_selected_features.json
- 对比图：fig03a_plus_recombine_arena.png
___
## S12.5 - 补测

已为你升级好 [03a_plus_feature_recombine.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/03a_plus_feature_recombine.py)！这次改动做了 3 件事：

1. **补齐 `Only_CMI(8)` 单算法消融**：凑齐 `Only_CMI (A)` vs `Only_Boruta (B)` vs `CMI_Boruta (A+B)` 的完整双模块闭环；
2. **新增 `mRMR_Boruta(8)` 组合**：用 `Boruta` 替掉 `RFECV` 搭档 `mRMR`，实测检验能否修复 `mRMR` 之前的短板；
3. **内置增量复用加速**：脚本会自动读取之前生成的 `03a_plus_recombine_results.xlsx`，跳过已跑完的 7 组老方案，**只训练本次新增的 2 组方案（共 6 次训练，约 2 分钟搞定）**，并自动更新汇总表、JSON 与总榜图！

---

### ▶ 请在 VS Code 终端运行（约 2 分钟）

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/03a_plus_feature_recombine.py
```

跑完后把终端最后打印的 **“核心闭环消融检查”** 和 **“终极三模型均值总榜”** 发给我（或者交给分析对话细看后把结论带回来），我们就立刻封箱特征层，进入 **Step 3B（信号分解真有效 vs 伪泄露实测）**！

（附：语法预检已通过 `SYNTAX_OK`，可直接运行！）
___
## S13 - 信号分解

**Step 3B 代码已全部写好**（已通过语法预检），并同步更新了 [EXPERIMENT_GUIDE.md](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/EXPERIMENT_GUIDE.md)：

- 核心分解模块：[src/signal_decomp.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/src/signal_decomp.py)
  - 纯 NumPy / PyWavelets 实现，无需额外装 `vmdpy`：包含 **窗口级因果小波 `Causal-DWT`**、批量向量化 **窗口级因果变分模态分解 `Causal-VMD`**，以及反面教材 **`Global_VMD_LEAKY`（离线全序列泄露对照组）**。
- 实测擂台脚本：[scripts/03b_decomposition_arena.py](file:///F:/University/LAB/DEEP_LEARNING/06_article/wind_speed_exp/scripts/03b_decomposition_arena.py)
  - 自动加载你的主力特征 **`Only_CMI(8)`**（在 `BiGRU` + `TCN` 上全量评测 4 组方案）和备选 **`CMI_Boruta(8)`**（在 `BiGRU` 上同步对照），共 11 组 GPU 实验。

---

### ▶ 请在 VS Code 终端运行 Step 3B（预计总耗时 4～6 分钟）

```powershell
D:\anaconda\conda\envs\pytorch\python.exe scripts/03b_decomposition_arena.py
```

---

### ▶ 跑完后的产物与交接
1. 完整对比表：`results/tables/03b_decomposition_arena_results.xlsx`
2. 二合一学术诊断图：`results/figures/fig03b_decomposition_arena.png`（左图直观对比无泄露分解 vs 泄露虚高红线，右图展示单窗口因果分解波形）

跑完后把结果交给分析对话细看，或者直接把结论带回来，我们马上根据实测结果决定**“外部分解留不留”**，然后直接杀入最激动人心的 **Step 4（互补混合预测主干搭建与逐级消融）**！

（附：小波与 VMD 底层函数单元测试也已通过：`DWT 重构误差 3.6e-7`、`VMD 形状与数值全正常`，可以放心开跑！）

___
# S2

## S21 - 开测主模型模块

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
