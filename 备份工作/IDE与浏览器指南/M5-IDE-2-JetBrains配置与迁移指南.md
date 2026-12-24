# M5-IDE-2：JetBrains 全家桶（PyCharm & IntelliJ IDEA）配置与迁移指南

> [!INFO] 备份文件放在哪里？
> 已备份至移动硬盘：`H:\PC_Migration_202612\03_Software_And_Sys\IDE_And_Editors\JetBrains\`（新机盘符记为 `<BACKUP>:\`）
> - **`Configs\PyCharm2026.2\`**（**17.6 MB**）：PyCharm 个人设置、快捷键、代码风格、插件与 `jdk.table.xml`（已自动剔除几年前批量生成的 70+ 个空占坑版本目录）
> - **`Configs\IntelliJIdea2021.3\`**（**110.49 MB**）：IDEA 设置、插件、主题、JDBC 驱动与环境配置
> - **`Installers\`**（**1.56 GB**）：保留了旧机原有的 `pycharm-2026.2.1.exe`（905.8 MB）和 `ideaIU-2021.3.2.exe`（657.6 MB）安装包

---

## 一、新电脑怎么下载与安装（官网优先 + 近年变化提醒）

> [!TIP] JetBrains 近年变化（重要！）
> 1. **统一版安装包与免费政策**：自 2025.1 起 JetBrains 已将 PyCharm / IntelliJ IDEA 等合并为**统一安装包**，核心基础功能（包括基础 Python / Jupyter / Java 开发）对个人免费；进阶专业功能（如数据库工具、Spring Boot 深度支持等）需授权。
> 2. **教育免费授权最省心**：如果你还有高校 `.edu.cn` 邮箱或学信网证明，建议直接去 JetBrains 官网申请**免费学生教育授权**，登录账号就能正版激活全套且开启官方云同步，比折腾本地 `*_VM_OPTIONS` 补丁干净得多！

### 下载渠道（三选一）
- **渠道 1 · 官网下载最新版（推荐）**：
  - PyCharm：**https://www.jetbrains.com/pycharm/download/**
  - IntelliJ IDEA：**https://www.jetbrains.com/idea/download/**（如需要历史特定版，可在页面找 `Other versions`）
- **渠道 2 · 直接使用 H 盘备份的原版安装包（最快免下载）**：
  - 双击 `<BACKUP>:\PC_Migration_202612\03_Software_And_Sys\IDE_And_Editors\JetBrains\Installers\` 里的 `pycharm-2026.2.1.exe` 或 `ideaIU-2021.3.2.exe` 安装到 `D:\JetBrains\`。
- **渠道 3 · `winget` 命令行安装**：
  ```powershell
  winget install JetBrains.PyCharm --source winget --accept-source-agreements --accept-package-agreements
  winget install JetBrains.IntelliJIDEA --source winget --accept-source-agreements --accept-package-agreements
  ```
  *(若只需要开源纯社区老版，对应 ID 为 `JetBrains.PyCharm.Community` / `JetBrains.IntelliJIDEA.Community`。)*

---

## 二、怎么恢复旧电脑配置（装好后先别急着打开项目）

1. 先分别打开一次新装的 PyCharm / IDEA 再退出，或者直接在 PowerShell 提前建好目录拷入备份配置（⚠️ 若新装的是不同大版本号，如 `PyCharm2026.3`，打开新 IDE 时选 **`Import Settings`（导入配置）** 指向下面备份目录或改对应版本号文件夹名即可）：
   ```powershell
   $backup = "H:"  # 改成移动硬盘实际盘符
   $jbSrc  = "$backup\PC_Migration_202612\03_Software_And_Sys\IDE_And_Editors\JetBrains\Configs"
   $jbDst  = "$env:APPDATA\JetBrains"
   New-Item -ItemType Directory -Path $jbDst -Force | Out-Null

   robocopy "$jbSrc\PyCharm2026.2" "$jbDst\PyCharm2026.2" /E /R:1 /W:1
   robocopy "$jbSrc\IntelliJIdea2021.3" "$jbDst\IntelliJIdea2021.3" /E /R:1 /W:1
   ```
2. **⚠️ 关于旧机激活环境变量提醒**：
   - 旧电脑系统用户变量里曾存在 `PYCHARM_VM_OPTIONS` / `IDEA_VM_OPTIONS` 等指向 `F:\ja-netfilter-all\vmoptions\...`（实际文件在 `F:\代码测试用文件\ja-netfilter-all`）。
   - 如果新电脑改用正版学生教育授权或免费版，**千万不要在新机设置那些 `*_VM_OPTIONS` 变量**；若你仍沿用旧机 `ja-netfilter` 方式，需把文件夹迁到新电脑并重新配置对应路径的环境变量。

---

## 三、针对各自语言必须做的配置（核心清单）

### 1. PyCharm（Python / PyTorch / Jupyter 科研开发）

旧机 `jdk.table.xml` 曾绑定旧路径 `D:/anaconda/anaconda3/python.exe` 与 `D:/anaconda/conda/envs/pytorch/python.exe`。新电脑装完 Anaconda3 并重建 `pytorch` 环境后，打开项目务必做以下 4 项设置：

1. **重新绑定 Python / Conda 解释器（必做）**：
   - `File` → `Settings`（`Ctrl+Alt+S`）→ `Project: <项目名>` → **`Python Interpreter`** → 右上角 `Add Interpreter` → `Add Local Interpreter...`
   - 左侧选 **`Conda Environment`** → `Use existing environment` → 选 **`pytorch`**（或直接选 `System Interpreter` 指向 `D:\anaconda3\envs\pytorch\python.exe`）。
2. **核对文件编码为 `UTF-8`（防中文注释/读取数据报错）**：
   - `Settings` → `Editor` → **`File Encodings`** → `Global Encoding`、`Project Encoding`、`Default encoding for properties files` 全部设为 **`UTF-8`**（建议勾选 `Transparent native-to-ascii conversion`）。
3. **Jupyter Notebook 内核确认**：
   - 打开 `.ipynb` 文件时，右上角 Managed Server 选 **`pytorch`** 环境的 Python 解释器（确保该环境已装 `ipykernel`）。
4. **终端与环境变量检查**：
   - `Settings` → `Tools` → **`Terminal`** → `Shell path` 确认是 `powershell.exe` 或 `cmd.exe`，勾选 `Activate virtualenv`。

---

### 2. IntelliJ IDEA（Java / Maven / Spring Boot 开发）

旧机 `jdk.table.xml` 曾绑定 `C:/Program Files/Java/jdk1.8.0_291`（以及古老的 JDK 1.7）。新电脑按 `Java环境搭建指南.md` 装好 Temurin JDK 后，打开 Java 项目务必做以下 4 项设置：

1. **重新绑定 Project SDK（必做）**：
   - `File` → `Project Structure...`（`Ctrl+Alt+Shift+S`）→ **`Project`** → `SDK` 下拉点击 `Add SDK` → `JDK...` → 选中新电脑的 Temurin JDK（例如 JDK 8 或 JDK 21）。
   - `Language level` 选与你当前项目匹配的级别（如 `8 - Lambdas...` 或 `21`）。
2. **配置 Maven 与国内加速镜像（做 Java Web / Spring Boot 必配）**：
   - `Settings` → `Build, Execution, Deployment` → `Build Tools` → **`Maven`**；
   - 如果需要加速下载依赖：在 `C:\Users\<新用户名>\.m2\settings.xml` 配好阿里云 Maven 镜像仓库（并把 `Local repository` 改到 D 盘如 `D:\maven_repo` 防占 C 盘），如果使用 IDEA 自带 `Bundled (Maven 3)` 也可直接生效。
   - 同时在 `Build Tools` → `Maven` → `Importing` 勾选重要变更自动重载。
3. **开启注解处理器（防止 Lombok `@Data` 等报错）**：
   - `Settings` → `Build, Execution, Deployment` → `Compiler` → **`Annotation Processors`** → 勾选 **`Enable annotation processing`**。
4. **统一文件与控制台编码为 `UTF-8`**：
   - `Settings` → `Editor` → **`File Encodings`** → 全设 `UTF-8`（防止写中文输出到控制台乱码）。

---

## 四、新电脑验收标准

1. **PyCharm**：打开 `windSpeedPredictionLearning` 等项目，右下角正确显示 `pytorch` 解释器，运行一段 `import torch` 代码不报错。
2. **IDEA**：新建或打开一个 Maven/Java 项目，能正常识别 JDK、`import` 提示正常、`main` 方法直接跑通且中文输出无乱码。
