# M5-IDE-1：Visual Studio Code 配置与分语言迁移指南（Windows 11 新电脑）

> [!INFO] 备份文件放在哪里？
> 已从旧电脑备份并导出至移动硬盘：`H:\PC_Migration_202612\03_Software_And_Sys\IDE_And_Editors\VSCode\`（新机盘符记为 `<BACKUP>:\`）
> - `settings.json`（3.8 KB）：你的全部编辑器、主题、格式化与各语言核心配置
> - `keybindings.json`（2.1 KB）：你的自定义快捷键（如 `Alt+O` 开 Live Server、`Ctrl+Shift+F10` 跑 Java 等）
> - `snippets\html.json`（2.3 KB）：你自建的代码片段（`creatreact`、`vueapp`、`xzs`）
> - `argv.json`（1.0 KB）：启动参数（含界面中文 `"locale": "zh-cn"`）
> - `extensions_list.txt` & `extensions_with_versions.txt`：旧机全部 **76 个扩展**完整清单
> - `install_extensions.ps1`：一键批量重装全部扩展的 PowerShell 脚本（兜底用）

---

## 一、关于 Settings Sync（官方同步功能）：能省多少事？有哪些坑？

已核实你旧电脑**确实开启了 VS Code 官方 Settings Sync**（最近一次同步在 `2026-12-21`）。

- **能自动解决的部分**：新电脑装好 VS Code 并登录同一个微软/GitHub 账号打开 Settings Sync 后，大部分设置、快捷键、代码片段和扩展列表会自动拉下来，确实不用太慌。
- **Sync 解决不了的 3 个坑（必须结合本指南手动检查/修正）**：
  1. **旧电脑写死的绝对路径会失效**：你旧机 `settings.json` 里写死了 `D:\anaconda\anaconda3\python.exe`、`D:\MinGW\mingw64\include` 和早已不存在的 `C:\openjdk\jdk-11.0.10+9`，Sync 照搬过来会导致 Python/C++/Java 插件报错。
  2. **国内网络下扩展同步可能卡住**：若登录 Sync 后扩展一直转圈装不全，直接用移动硬盘里的 `install_extensions.ps1`（或手动装核心扩展）更稳。
  3. **历史冗余插件也被一起同步过来了**：你旧机有 **76 个插件**（含近 10 个不常用的主题，以及已过时的 `vetur`、`beautify`），新电脑建议趁机删掉冗余插件，只保留真正用的。

---

## 二、新电脑刚装上 VS Code 要干什么（通用初始化）

### 第 1 步：下载与安装（官网优先，`winget` 备选）
- **渠道 1 · 官网下载（推荐）**：**https://code.visualstudio.com/download** → 下载 **Windows x64 User Installer**。
  - 安装向导勾选页面：**务必全部勾上**“将‘通过 Code 打开’添加到文件/目录右键菜单”以及“添加到 `PATH`”。
- **渠道 2 · `winget` 命令行安装**：
  ```powershell
  winget install Microsoft.VisualStudioCode --source winget --accept-source-agreements --accept-package-agreements
  ```

### 第 2 步：恢复设置与插件（二选一）
- **方式 A（优先）：登录 Settings Sync** → 左下角头像 `打开设置同步 (Turn on Settings Sync)` → 登录你的账号等待同步完成 → **然后务必按下面第三节修改旧机失效路径**。
- **方式 B（离线/网络慢时兜底恢复）**：在 PowerShell 执行：
  ```powershell
  $backup = "H:"  # 改成移动硬盘在新电脑的实际盘符
  $src = "$backup\PC_Migration_202612\03_Software_And_Sys\IDE_And_Editors\VSCode"
  $dst = "$env:APPDATA\Code\User"
  New-Item -ItemType Directory -Path "$dst\snippets" -Force | Out-Null
  Copy-Item "$src\settings.json", "$src\keybindings.json" $dst -Force
  Copy-Item "$src\snippets\*" "$dst\snippets\" -Force
  # 批量重装全部旧插件（若想精简可先编辑 extensions_list.txt 删掉不需要的主题/老插件再运行）：
  Get-Content "$src\extensions_list.txt" | ForEach-Object { code --install-extension $_ }
  ```

### 第 3 步：核对你的常用习惯是否生效
- **中文界面**：安装扩展 `ms-ceintl.vscode-language-pack-zh-hans`（若未切换中文，`Ctrl+Shift+P` 搜 `Configure Display Language` 选 `zh-cn` 重启）。
- **你的核心偏好（已存在 `settings.json` 与 `keybindings.json`）**：
  - 主题 `Tokyo Night Light` + 图标 `vscode-icons` + 字号 `16` + 自动换行 `on` + 失去焦点自动保存（`onFocusChange`）+ 保存时自动格式化（`formatOnSave: true`）
  - 终端默认 `Command Prompt`，打开目录跟随当前文件（`${fileDirname}`），已关闭“是否信任作者”弹窗
  - 自定义改键：`Alt+O` 启动 Live Server、`Ctrl+Shift+F10` 运行当前 Java 文件、`Alt+F1` 打开命令面板

---

## 三、分语言详细配置教程（新电脑逐个跑通）

> [!IMPORTANT] 前置提醒
> 下面每种语言的 VS Code 配置，都**前提要求你已经按 `语言环境搭建/` 里的指南装好了对应语言本体**（Anaconda3 / MinGW GCC / JDK / Node.js）。

---

### 1. Python（含 Jupyter Notebook & 深度学习）

- **必装核心扩展**：
  - `ms-python.python`（Python 主插件）
  - `ms-python.vscode-pylance`（代码提示与类型检查）
  - `ms-python.debugpy`（断点调试）
  - `ms-python.vscode-python-envs` & `ms-python.isort`
  - `charliermarsh.ruff`（⚠️ **你的 `settings.json` 指定了用 `ruff` 作为 `[python]` 默认格式化工具**，务必装它）
  - `ms-toolsai.jupyter` + `ms-toolsai.jupyter-renderers`（跑 `.ipynb` 笔记本）
- **新电脑配置步骤**：
  1. **修正 `settings.json` 里的旧路径**：打开设置 JSON（`Ctrl+Shift+P` → `Preferences: Open User Settings (JSON)`），找到下面两处改成你新电脑 Anaconda3 的实际路径（例如 `D:\anaconda3\python.exe`）：
     ```json
     "python.defaultInterpreterPath": "D:\\anaconda3\\python.exe",
     "python-envs.globalSearchPaths": [
       "D:\\anaconda3\\python.exe"
     ]
     ```
  2. **选择虚拟环境（跑深度学习必做）**：
     - 打开任意 `.py` 文件 → 按 `Ctrl+Shift+P` → 输入 **`Python: Select Interpreter`** → 选择 `pytorch` 环境（也可以点右下角状态栏的 Python 版本号切换）。
     - 打开 `.ipynb` 文件 → 点击右上角 **`Select Kernel`（选择内核）** → **`Python Environments...`** → 选 `pytorch`（需确保该环境装了 `ipykernel`，见 Python 搭建指南）。
  3. **终端自动激活环境**：你已开启 `"python.terminal.activateEnvInCurrentTerminal": true`，且默认终端是 `Command Prompt`。按右上角三角形运行 `.py` 时会自动激活环境（若改用 PowerShell 终端，确保此前跑过 `conda init powershell` 且允许运行脚本）。

---

### 2. C / C++（配合 MinGW GCC 15.1.0 & CMake）

- **必装核心扩展**：
  - `ms-vscode.cpptools-extension-pack`（微软官方全家桶，含 `cpptools` 与 `cmake-tools`）
  - `danielpinto8zz6.c-cpp-compile-run`（⚠️ **你旧机用来一键编译并弹窗运行单文件 C/C++ 的插件**，已配 `"c-cpp-compile-run.run-in-external-terminal": true`）
  - `jeff-hykin.better-cpp-syntax`（更好看的 C++ 语法高亮）
- **新电脑配置步骤**：
  1. **前置确认**：先按 `C与CPP环境搭建指南.md` 解压 `mingw64_gcc15.1.0.zip` 到 `D:\MinGW\mingw64`，把 `D:\MinGW\mingw64\bin` 加进系统/用户 `PATH` 并重启 VS Code。
  2. **核对 `settings.json` 头文件与编译器路径**：打开 `settings.json`，确认并补全下面两行（确保指向你解压的实际位置）：
     ```json
     "C_Cpp.default.includePath": [
       "D:\\MinGW\\mingw64\\include"
     ],
     "C_Cpp.default.compilerPath": "D:\\MinGW\\mingw64\\bin\\g++.exe"
     ```
  3. **怎么编译运行与调试**：
     - **刷题 / 单文件最快运行**：打开 `.cpp` 文件直接按 **`F6`**（由 `Compile Run` 插件在外部黑框窗口里编译运行，不和内置终端混在一起）。
     - **单步断点调试**：打开 `.cpp` 文件（⚠️ **注意：所在文件夹路径和文件名最好不要带中文**，否则 GDB 调试容易报错）→ 按 **`F5`** → 选 `C++ (GDB/LLDB)` → 选 **`g++.exe - 生成和调试活动文件`**，VS Code 会自动生成 `.vscode\tasks.json` 和 `launch.json`。
     - **多文件 CMake 工程**：底部状态栏选定 Kit 为 `GCC 15.1.0`，点 `Build` / `Debug` 即可。

---

### 3. Java（单文件练习 & Maven / Spring Boot 项目）

- **必装核心扩展**：
  - `vscjava.vscode-java-pack`（微软 Java 扩展包，包含 `redhat.java`、`java-debug`、`java-test`、`maven`、`gradle`）
  - `vscjava.vscode-spring-initializr`、`ecmel.vscode-spring-boot`（Spring Boot 用）
  - `formulahendry.code-runner`（单文件快速跑脚本）
- **⚠️ 必须修复的旧配置大坑**：
  - 你旧机 `settings.json` 第 15 行写着 `"java.home": "C:\\openjdk\\jdk-11.0.10+9"`，这在新版 `redhat.java` 插件里**已经废弃且路径不存在**！
  - **新版本插件规则**：`redhat.java` 语言服务器**必须使用 JDK 17 或 JDK 21 启动**（哪怕你的工程代码是用 JDK 8 写的）。
- **新电脑正确配置步骤**：
  1. 按 `Java环境搭建指南.md` 装好 **Temurin JDK 21**（必备，给 VS Code 插件本身用）+ 如需跑老课设再装 **Temurin JDK 8**。
  2. 打开 `settings.json`，**删掉老的 `"java.home"` 那一行**，改成下面这样（路径按你新电脑实际安装目录填）：
     ```json
     "java.jdt.ls.java.home": "C:\\Program Files\\Eclipse Adoptium\\jdk-21.0.13.102-hotspot",
     "java.configuration.runtimes": [
       {
         "name": "JavaSE-1.8",
         "path": "C:\\Program Files\\Eclipse Adoptium\\jdk-8.0.514.1-hotspot",
         "default": true
       },
       {
         "name": "JavaSE-21",
         "path": "C:\\Program Files\\Eclipse Adoptium\\jdk-21.0.13.102-hotspot"
       }
     ]
     ```
  3. **怎么运行 Java**：
     - **标准推荐（含包名/Maven/SpringBoot/调试都支持）**：直接点 `main` 方法上方出现的 **`Run | Debug`** 按钮，或者按你自设的快捷键 **`Ctrl+Shift+F10`**。
     - **单文件快速运行（无 `package` 声明的简单练习）**：可用 `Code Runner`（你已在 `settings.json` 里配好了 `-encoding utf-8` 防中文乱码）。

---

### 4. 前端与杂项（HTML / CSS / Less / JS / React / Vue / Markdown）

- **核心扩展分类清单（外加精简淘汰提醒）**：
  - **Vue 开发**：`Vue.volar`（Vue 3 官方主力）。
    - ⚠️ **清理建议**：旧机同时装了 **`octref.vetur`**（老 Vue 2 插件，已停止维护且和 Volar 冲突，你在旧机不得不关了 vetur 的补全和校验）。新电脑**建议卸载 `octref.vetur`**，只留 `Vue.volar`！
  - **React / JS 片段**：`dsznajder.es7-react-js-snippets`、`burkeholland.simple-react-snippets`、`xabikos.javascriptsnippets`
  - **格式化与代码检查**：`esbenp.prettier-vscode`、`dbaeumer.vscode-eslint`
    - ⚠️ **清理建议**：旧机 `[less]` 用了早已停更的 **`HookyQR.beautify`**。新电脑建议**卸载 `HookyQR.beautify`**，把 `settings.json` 里 `[less]` 的默认格式化器也改成 `"esbenp.prettier-vscode"`。
  - **HTML / CSS / Less 工具链**：
    - `ritwickdey.liveserver`（本地热更新服务器，你改了快捷键：**在 HTML 里按 `Alt+O` 一键浏览器预览**）
    - `mrcrowl.easy-less`（保存 `.less` 自动编译出 `../css/` 下的 `.css`，已写在 `settings.json`）
    - `formulahendry.auto-close-tag`、`formulahendry.auto-rename-tag`、`ecmel.vscode-html-css`、`pranaygp.vscode-css-peek`、`cipchk.cssrem`（`rootFontSize: 37.5`）、`liurongqing.px2vw`、`naumovs.color-highlight`、`kisstkondoros.vscode-gutter-preview`、`christian-kohler.path-intellisense`
  - **你的自定义 HTML 快捷片段**（已备份在 `snippets\html.json`）：
    - 在 `.html` 文件里敲 **`creatreact`** → 自动展开 React 18 + Babel CDN 练习模板；
    - 敲 **`vueapp`** → 自动展开 Vue 3 CDN 模板；
    - 敲 **`xzs`** → 插入 `{/**/}` JSX 注释。
  - **Git 与 Markdown 辅助**：`eamodio.gitlens`、`mhutchie.git-graph`、`donjayamanne.githistory`、`yzhang.markdown-all-in-one`、`shd101wyy.markdown-preview-enhanced`、`mechatroner.rainbow-csv`、`intellsmi.comment-translate`

---

## 四、新电脑验收标准

在装好各语言运行时并完成上述 VS Code 配置后，逐个测试：
1. **Python**：打开一个 `.py` 和 `.ipynb`，右下角能选中 `pytorch` 环境并成功运行输出 `torch.cuda.is_available()`；保存 `.py` 时 `Ruff` 自动格式化生效。
2. **C++**：新建 `test.cpp` 按 **`F6`**（`Compile Run`）能弹出黑框运行成功；按 **`F5`** 能命中普通断点。
3. **Java**：新建 `Test.java` 点 `Run`（或按 `Ctrl+Shift+F10`）无 `"java.home"` 报错并正常输出中文。
4. **前端**：打开 `.html` 敲 `vueapp` 或 `creatreact` 能补全，按 **`Alt+O`** 能用 Live Server 在浏览器打开，保存 `.js`/`.css` 自动触发 Prettier 格式化。
