# Python 与 Conda 环境搭建指南（Windows 11 新电脑）

> [!INFO] 备份产物位置（编码端导出）
> 旧机导出清单位于移动硬盘：`H:\PC_Migration_202612\02_Dev_And_AI\Python_Conda\`（新机盘符记为 `<BACKUP>:\`）
> - `user_.condarc` / `anaconda3_root_.condarc`：旧机 `.condarc`
> - `base_from_history.yml` / `base_no_builds.yml` / `base_full.yml` / `base_pip_freeze.txt`
> - `pytorch_from_history.yml` / `pytorch_no_builds.yml` / `pytorch_full.yml` / `pytorch_pip_freeze.txt`
> - `system_snapshot.txt`：旧机硬件（GTX 1660 Ti）、驱动、PATH 与变量快照

---

## 一、旧电脑真实设置快照（还原基准）

| 项目 | 旧电脑实际配置 |
| :--- | :--- |
| **发行版与路径** | Anaconda (`conda 25.5.1`) 装在 `D:\anaconda\anaconda3` |
| **`.condarc` 位置与内容** | `C:\Users\yexin\.condarc`（且 `anaconda3` 根目录也有一份相同文件）：<br>`channels: [defaults]`，`envs_dirs: [D:\anaconda\conda\envs]`，`pkgs_dirs: [D:\anaconda\conda\pkgs]` |
| **环境 1：`base`** | Python `3.13.5`（Anaconda 全家桶） |
| **环境 2：`pytorch`** | Python `3.9.25`（初始手装 `python=3.9` + `ipykernel`）<br>核心库：`torch 2.7.1+cu118`、`torchvision 0.22.1+cu118`、`torchaudio 2.7.1+cu118`、`tensorflow 2.20.0`、`keras 3.10.0`、`jax 0.4.30`、`scikit-learn 1.6.1`、`lightgbm 4.6.0`、`shap 0.49.1`、`numpy 2.0.2`、`pandas 2.3.3`、`matplotlib 3.9.4`、`seaborn 0.13.2`、`opencv-python` 等 |
| **GPU 与 CUDA（含 M3-05）** | GTX 1660 Ti（驱动 572.16），装过系统级 CUDA `11.8`（`CUDA_PATH_V11_8`）；D 盘留存 `D:\cuda_11.8.0_522.06_windows.exe`（2.99 GB，未拷贝，按需走官网重下） |
| **终端与环境变量** | 1. User PATH 手动加了 `D:\anaconda\anaconda3`、`...\Scripts`、`...\Library\bin`<br>2. `Documents\WindowsPowerShell\profile.ps1` 跑过 `conda init powershell`<br>3. 环境变量含 `PYTHONUTF8=1` |

---

## 二、相比旧电脑的改进建议（新电脑推荐这样做）

> [!TIP] 保留目标与改进原则
> 目标是**继续使用你习惯的 Anaconda3，并跑通原来的风速预测 / 深度学习代码**，同时修复旧电脑“路径分裂、PATH 污染、多框架混装”这几个坑：

1. **安装路径统一，不要两份 `.condarc` 分裂**
   - **旧机问题**：Anaconda 本体装在 `D:\anaconda\anaconda3`，又在安装目录和用户目录放了两份 `.condarc`，把环境拆到 `D:\anaconda\conda\envs`，还留下过 `上次卸载删不掉的东西`。
   - **更好做法**：新电脑装 Anaconda3 时直接指定单层目录 **`D:\anaconda3`**，只保留 `C:\Users\<新用户名>\.condarc` 这一份用户配置（环境和缓存自然就在 `D:\anaconda3\envs` 与 `D:\anaconda3\pkgs`，结构最干净、以后卸载也彻底；若装在 C 盘才需要用 `.condarc` 把 `envs_dirs`/`pkgs_dirs` 改到 D 盘）。
2. **不要手动把 Anaconda3 塞进 `PATH`，用 `conda init` 管理**
   - **旧机问题**：User `PATH` 硬塞了 3 条 Anaconda 路径，容易和其他 Python / 工具链打架。
   - **更好做法**：安装向导里**不要勾选 “Add Anaconda3 to my PATH environment variable”**；装完用开始菜单里的 `Anaconda PowerShell Prompt` 执行 `conda init powershell` 即可。嫌每次开普通终端自动激活 `(base)` 慢，可设 `conda config --set auto_activate_base false`。
3. **保持 `base` 环境纯净，业务/实验一律单独建环境**
   - **更好做法**：Anaconda3 的 `base` 自带包已经很多，日常开发或深度学习不要往 `base` 里乱 `pip install`，每个方向用 `conda create -n <名字>` 独立建环境，出问题删了重建不影响 Anaconda 本体。
4. **GPU 与 PyTorch 不要死锁旧机的 `cu118`**
   - **旧机问题**：GTX 1660 Ti 用的 `cu118` + 额外装了系统级 CUDA 11.8 Toolkit。
   - **更好做法**：PyTorch 的 pip wheel **自带 CUDA 运行时**，新电脑只需装最新 **NVIDIA 显卡驱动**即可，通常**不需要单独装系统级 CUDA Toolkit**（除非要自己编译 CUDA C++ 算子）。去 PyTorch 官网按新显卡选最新稳定版（如 `cu124`/`cu126`/`cu128`；若新机是 RTX 50 系必须 `cu128`）。
5. **不要把 PyTorch + TensorFlow + JAX 混装在一个 `Python 3.9` 环境里**
   - **旧机问题**：`pytorch` 环境同时混装 `torch 2.7.1`、`tensorflow 2.20`、`jax 0.4.30`，极易引发 `protobuf` / `numpy` 冲突，且 Python 3.9 较老。
   - **更好做法**：`pytorch` 环境专注放 PyTorch + 数据科学/画图库（Python 推荐 `3.10` 或 `3.11`，除非旧代码强绑定 `3.9` 才继续 `3.9`）；若新项目还要跑 TensorFlow，单独 `conda create -n tf python=3.10` 隔离。
6. **补充实用优化（可选）**
   - **关闭 Windows 商店伪 Python 占位**：Windows 设置 → 应用 → 高级应用设置 → 应用执行别名 → 关闭 `python.exe` 和 `python3.exe`。
   - **日常轻量脚本可选装 `uv`**：除深度学习依赖 CUDA 的项目外，普通纯 Python 小脚本安装 `uv`，建虚拟环境比 conda/pip 快几十倍。

---

## 三、新电脑详细安装与还原步骤

### 第 1 步：清理 Windows 占位并安装 Anaconda3
1. 关闭 Windows 应用执行别名：`设置` → `应用` → `高级应用设置` → `应用执行别名` → 关闭 `python.exe`、`python3.exe`。
2. **安装 Anaconda3 到 D 盘**（官网下载安装包 或 `winget` 命令行二选一，如果 `winget` 慢直接走官网下载）：
   - **渠道 1 · 官网图形安装包（推荐，速度可控、不卡命令行）**：
     - 官网下载地址：**https://www.anaconda.com/download** （页面选 Windows 64-Bit Graphical Installer 下载 `.exe`；若官网下载极慢，可去国内清华镜像站 `anaconda/archive/` 目录挑选最新 `Anaconda3-*-Windows-x86_64.exe`）。
     - 安装类型选 **`Just Me (recommended)`**（避免多用户权限问题）；
     - 安装路径改为 **`D:\anaconda3`**（或沿用你的习惯 `D:\anaconda\anaconda3`）；
     - 高级选项中：**不要勾选** `Add Anaconda3 to my PATH environment variable`，可勾选 `Register Anaconda3 as my default Python`；安装完成后建议选清缓存（`Clear the package cache upon completion`）省空间。
   - **渠道 2 · `winget` 命令行一键安装（网络顺畅时图省事用）**：
     ```powershell
     winget install Anaconda.Anaconda3 --source winget --accept-source-agreements --accept-package-agreements --location "D:\anaconda3"
     ```
3. **初始化 PowerShell 终端**（从开始菜单打开 **`Anaconda PowerShell Prompt`**）：
   ```powershell
   conda init powershell
   # 可选：关闭默认自动进 (base)，让普通 PowerShell 启动更快（需要时手动 conda activate base）
   conda config --set auto_activate_base false
   ```
   *(若新开普通 PowerShell 提示“禁止运行脚本”，执行一次：`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)*

### 第 2 步：还原 `.condarc` 与 `pip` 镜像源 + `PYTHONUTF8`
1. **配置 `.condarc`**（`C:\Users\<新用户名>\.condarc`）：
   - **若希望完全按旧机目录习惯**，参考 `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\Python_Conda\user_.condarc`（注意把路径改到新机实际盘符）。
   - **推荐优化版配置**（直接运行命令生成，加 `conda-forge` 与默认路径）：
     ```powershell
     conda config --add channels conda-forge
     conda config --set show_channel_urls yes
     ```
     *(若在国内下载慢，可在 `.condarc` 中配清华/中科大镜像，注意代理开启时也可直连官方源)*
2. **设置中文编码兜底（还原旧机 `PYTHONUTF8=1`）**：
   ```powershell
   [Environment]::SetEnvironmentVariable("PYTHONUTF8", "1", "User")
   ```
3. **可选：配置 `pip` 国内镜像**（如需要加速）：
   ```powershell
   pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
   ```

### 第 3 步：重建 `pytorch` 深度学习环境（提供 2 种方式）

#### 方式 A：推荐干净重建（适配新显卡，避免依赖打架）
1. 创建环境并装 Jupyter 内核支持（如果旧代码强依赖 3.9，把 `3.10` 改回 `3.9`）：
   ```powershell
   conda create -n pytorch python=3.10 ipykernel -y
   conda activate pytorch
   ```
2. **安装 GPU 版 PyTorch**（先确认新机 NVIDIA 驱动已装，运行 `nvidia-smi` 检查右上角最高支持 CUDA 版本）：
   ```powershell
   # 示例：若支持 CUDA 12.6 / 12.8（请以 https://pytorch.org/get-started/locally/ 为准）
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   # 若必须严格复刻旧机 CUDA 11.8：
   # pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118
   ```
3. **安装旧机常用的数据科学 / 机器学习 / 画图库**（按旧机 `pytorch_no_builds.yml` 提取的实际常用包，已剔除易冲突的 TF/JAX 与底层构建号）：
   ```powershell
   pip install numpy pandas scipy scikit-learn lightgbm shap statsmodels `
     matplotlib seaborn opencv-python pillow openpyxl tqdm pyyaml `
     ipympl ipywidgets dcor numba networkx nltk rich
   ```
   *(注：如果确定旧项目还需要 TensorFlow/Keras，建议另建 `conda create -n tf python=3.10` 再 `pip install tensorflow`；如果只要 1:1 复现所有库，可在确保同版本下补装 `tensorflow keras jax`)*

#### 方式 B：严格 1:1 按旧机完整清单复原（仅当必须与旧机完全一致时使用）
> ⚠️ 注意：旧机导出的 `pytorch_no_builds.yml` 中 `pip:` 部分含 `+cu118` 后缀，且末尾有旧机 `prefix:`。新电脑如果直接 `conda env create -f pytorch_no_builds.yml`，需提前给 pip 加 PyTorch cu118 源并忽略本机差异，步骤如下：
1. 复制 `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\Python_Conda\pytorch_no_builds.yml` 到新机临时目录。
2. 删除文件最后一行的 `prefix: D:\anaconda\conda\envs\pytorch`（以及若报错的 Windows 底层运行时行 `vc14_runtime` / `vs2015_runtime` / `ucrt`）。
3. 临时设置 PyTorch extra-index 后创建：
   ```powershell
   $env:PIP_EXTRA_INDEX_URL = "https://download.pytorch.org/whl/cu118"
   conda env create -f pytorch_no_builds.yml
   Remove-Item Env:PIP_EXTRA_INDEX_URL
   ```

### 第 4 步：可选安装 `uv`（轻量日常 Python 推荐）
- **官方安装脚本（推荐，PowerShell 直接运行）**：
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **或去 GitHub 手动下载二进制包**：**https://github.com/astral-sh/uv/releases** （下载 `uv-x86_64-pc-windows-msvc.zip` 解压后把目录加进 `PATH`）
- **或 `winget` 安装**：`winget install --id=astral-sh.uv -e`

### 第 5 步：系统级 CUDA Toolkit 下载说明（M3-05 已并入）
- **何时不用装**：日常跑 PyTorch / TensorFlow 训练和推理，**只要装好新电脑 NVIDIA 显卡驱动**，pip 安装的 `torch` 自带 CUDA 运行时，**不需要单独装系统级 CUDA Toolkit**。
- **何时才需要装**：当你需要本地从源码编译自定义 CUDA C++ 算子（如 `nvcc`、`flash-attn`、`mamba-ssm` 源码编译）时才安装，且版本应匹配新显卡与 PyTorch：
  - **最新正式版官网**：**https://developer.nvidia.com/cuda-downloads**
  - **历史版本归档（如确实仍需找 CUDA 11.8）**：**https://developer.nvidia.com/cuda-toolkit-archive** （旧机曾安装的是 `11.8.0`）

---

## 四、新电脑验收标准（逐条跑通即算成功）

在新的 PowerShell 窗口依次执行：
```powershell
conda --version
conda env list
conda activate pytorch
python --version
python -c "import torch, numpy, pandas, sklearn, lightgbm, matplotlib; print('torch:', torch.__version__, 'cuda_avail:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```
**通过标准**：
1. `conda env list` 能看到 `base` 和 `pytorch`；
2. `torch.cuda.is_available()` 返回 `True` 且打印出新电脑的 GPU 型号；
3. 常用包 `numpy`、`pandas`、`sklearn`、`lightgbm`、`matplotlib` 导入无报错；
4. 在 VS Code / PyCharm 中能正常识别并选中 `pytorch` 作为 Python / Jupyter 解释器。
