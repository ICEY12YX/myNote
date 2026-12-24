# M5-IDE-3：Visual Studio Community 2022 配置与迁移指南

> [!INFO] 备份文件放在哪里？
> 已从旧电脑备份至移动硬盘：`H:\PC_Migration_202612\03_Software_And_Sys\IDE_And_Editors\VS2022\CurrentSettings.vssettings`（约 303 KB）
> - 仅备份了你的界面/快捷键/字体等环境设置文件；Visual Studio 本体体积较大（十几 GB），新电脑直接通过官方安装器重装即可。

---

## 一、新电脑怎么下载与安装（官网优先，`winget` 备选）

- **渠道 1 · 官网下载（推荐，通过安装器可自由勾选工作负载与修改安装盘符）**：
  - 官方下载页：**https://visualstudio.microsoft.com/**（下载 **Community 社区版**免费使用；若官网已推新版且你想指定装回 2022，可访问历史下载页 **https://visualstudio.microsoft.com/vs/older-downloads/**）。
- **渠道 2 · `winget` 命令行安装安装器**：
  ```powershell
  winget install Microsoft.VisualStudio.2022.Community --source winget --accept-source-agreements --accept-package-agreements
  ```
- **⚠️ 装机省 C 盘空间提示**：
  - 运行 **Visual Studio Installer** 时，点击顶部 **`安装位置`** 标签页，把 **`Visual Studio IDE`** 和 **`下载缓存`** 路径都改到 **`D:\VS2022\`**（共享组件部分无法改，留默认即可），能省下 10+ GB C 盘空间。

---

## 二、针对各自语言要勾选的“工作负载 (Workload)”与配置

Visual Studio 安装时**什么语言就勾选对应的 Workload**，千万不要全选（全选会占上百 GB）：

### 1. C / C++ 开发（你旧机曾用于 C++ 课设与控制台开发）
- **安装器必勾工作负载**：
  - ☑️ **使用 C++ 的桌面开发（Desktop development with C++）**
    - 自动包含：MSVC C++ 编译器、Windows 11 SDK、CMake 工具支持、调试器。
- **装好后 C/C++ 常见配置提醒**：
  1. **解决 `scanf` / `strcpy` 报错（`C4996`）**：老教材代码用 `scanf` 时 VS 会报错阻断编译。可在对应项目 `右键项目 → 属性 → C/C++ → 预处理器 → 预处理器定义` 加上 **`_CRT_SECURE_NO_WARNINGS`**；或直接改用 `scanf_s` / `cin`。
  2. **防中文控制台乱码**：源文件建议保存为 UTF-8（或新建 `.editorconfig` 设 `charset = utf-8`）；若调试窗口汉字乱码，在 `项目属性 → C/C++ → 命令行` 附加选项加 `/utf-8`。

### 2. C# / .NET / WinForms / WPF 桌面开发（按需）
- **安装器必勾工作负载**：
  - ☑️ **.NET 桌面开发（.NET desktop development）**（仅当你以后写 C# 桌面程序或学校课程用到时才勾）。

### 3. Python / Web 前端（不建议在 VS 2022 里勾）
- 你已经有专门且更轻快的 **VS Code** 与 **PyCharm**，所以 VS 2022 安装器里**不需要勾选** Python 或 Node.js 工作负载，省磁盘空间。

---

## 三、怎么还原旧电脑设置

- **方式 A（微软账号自动同步）**：装好打开 VS 2022 登录你的微软账号，主题与基础偏好会自动同步。
- **方式 B（导入备份的 `.vssettings` 文件）**：
  1. 打开 Visual Studio 2022（可先点“继续但无需代码”进入主界面）；
  2. 顶部菜单 **`工具 (Tools)` → `导入和导出设置 (Import and Export Settings)`**；
  3. 选 **`导入选定的环境设置`** → `不，只导入新设置，覆盖我当前的设置` → 点击 **`浏览`** 选中：
     `<BACKUP>:\PC_Migration_202612\03_Software_And_Sys\IDE_And_Editors\VS2022\CurrentSettings.vssettings`
  4. 全选或按需勾选确定即可。

---

## 四、新电脑验收标准

打开 VS 2022 → `创建新项目` → 选 **`C++ 控制台应用`** → 按 **`Ctrl+F5`**（开始执行不调试）能成功编译并在终端弹出 Hello World。
