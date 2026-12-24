# Node.js 与前端环境搭建指南（Windows 11 新电脑）

> [!INFO] 备份产物位置（编码端导出）
> 旧机导出清单位于移动硬盘：`H:\PC_Migration_202612\02_Dev_And_AI\Node_JS\`（新机盘符记为 `<BACKUP>:\`）
> - `user_.npmrc` / `user_.yarnrc` / `user_.vuerc`：旧机包管理器配置文件
> - `npm_global_list.txt` & `npm_global_bins.txt`：旧机全局安装依赖与 CLI 可执行命令列表
> - `system_snapshot.txt`：Node/npm/yarn 版本、PATH 与 `NODE_PATH` 快照

---

## 一、旧电脑真实设置快照（还原基准）

| 项目 | 旧电脑实际配置 |
| :--- | :--- |
| **Node.js / npm** | **`Node v22.14.0`**（2025-02 发布，属 Node 22 LTS）+ **`npm 10.9.2`**，通过官方 `.msi` 装在 `D:\node\nodejs\` |
| **Yarn / pnpm** | **`yarn 1.22.22`**（Classic v1）；未安装 `pnpm` |
| **`.npmrc`** | `prefix=D:\node\nodejs\node_global`、`cache=D:\node\nodejs\node_cache`（把全局包与缓存放 D 盘省 C 盘空间） |
| **`.yarnrc`** | `registry "https://registry.npm.taobao.org"`（⚠️ **旧域名已停服，不可沿用**）、`cache-folder` / `global-folder` 在 `D:\node\nodejs\node_global\` |
| **`.vuerc`** | `{"useTaobaoRegistry": false, "packageManager": "npm"}` |
| **全局实际已装包** | 真正注册了全局命令的只有 `yarn` 和 `create-react-app`；另 `node_global` 内散装过 `webpack` / `webpack-cli` / `express`（且 `C:\Users\yexin\package.json` 误生成过 `webpack-cli` 依赖） |
| **环境变量** | User `PATH` 含 `D:\node\nodejs\node_global`；系统 `NODE_PATH=D:\node\nodejs\node_global\node_modules` |

---

## 二、这几年的技术变化与新电脑改进建议

> [!TIP] 关于版本：Node `v22.14.0` 并不算老，真正变天的是周边的工具链与镜像

1. **用 `fnm`（多版本管理器）替代单个 `.msi` 硬装（推荐）**
   - **背景**：旧机 `v22.14.0` 是 2025 年初的 Node 22 LTS（仍在长期支持期内，只是小版本可升到最新 LTS 如 22.x/24.x）。但跑老前端课程项目（常要求 Node 16/18）或新工具（要求 Node 22+）时，单版本很容易卡死。
   - **更好做法**：用 Rust 写的 **`fnm`（Fast Node Manager）** 一键切换版本（比传统 `nvm-windows` 更快且无弹窗）；如果确定只用一个版本，也建议装最新 **LTS（22.x 或 24.x）**。
2. **⚠️ 废弃旧淘宝域名 `registry.npm.taobao.org`，改用 `npmmirror.com`**
   - **旧机踩坑点**：`.yarnrc` 里写的是 `https://registry.npm.taobao.org`，该旧域名已于 2024 年正式下线停服，继续照抄会证书/连接失败。
   - **正确写法**：国内镜像统一改用 **`https://registry.npmmirror.com`**（或开稳定代理直连官方 `https://registry.npmjs.org`）。
3. **⚠️ 不要再全局装 `create-react-app`**
   - **技术变化**：React 官方已正式弃用/归档 `create-react-app`（CRA），官方脚手架全面转向 **Vite**（纯前端 SPA）或 **Next.js / React Router**。
   - **更好做法**：新开项目直接 `npm create vite@latest` 或 `pnpm create vite`，速度从几分钟缩短到几秒钟。
4. **用 `pnpm` 替代 `yarn 1.x`（并通过 Node 自带 Corepack 启用）**
   - **技术变化**：Yarn `1.22.22`（v1）早已停止功能更新；现代前端主流首选 **`pnpm`**（通过硬链接复用全局依赖，**能省下几个到几十 GB 磁盘空间**，且比 npm/yarn v1 快很多）。
   - **更好做法**：Node 22+ 自带 `corepack`，直接 `corepack enable` 就能按需自动调用 `pnpm` 和 `yarn`。
5. **不要在用户根目录建 `package.json`，也不要全局装 `webpack-cli`/`express` 或配置 `NODE_PATH`**
   - **旧机问题**：在 `C:\Users\yexin\` 误运行过 npm 导致多出 `package.json`，还把 `webpack`/`express` 装在全局并靠系统变量 `NODE_PATH` 引用。
   - **更好做法**：业务依赖一律安装到**具体项目文件夹内**；全局只保留包管理器或纯工具 CLI（如需要才装 `typescript` / `tsx` / AI CLI 等）；保持 `prefix` 和 `cache` 放 D 盘防占 C 盘即可，不需要设 `NODE_PATH`。

---

## 三、新电脑详细安装与还原步骤

### 方式 A：推荐现代方案（`fnm` 多版本管理 + `pnpm` + D 盘缓存）

1. **安装 `fnm` 并设置默认 Node LTS**（以下 2 种方式任选其一，如果 `winget` 慢直接走 GitHub 手动下载）：
   - **渠道 1 · GitHub 官方发布页手动下载**：
     1. 打开 **https://github.com/Schniz/fnm/releases** ，下载 Windows 压缩包（如 `fnm-windows.zip`）。
     2. 解压出 `fnm.exe` 放到固定目录（如 `D:\node\fnm\`），并将该目录加入用户的 `PATH` 环境变量。
   - **渠道 2 · `winget` 命令行安装**：
     ```powershell
     winget install Schniz.fnm --source winget --accept-source-agreements --accept-package-agreements
     ```
   *(装完重开终端)* 让 PowerShell 自动加载 `fnm`（追加到 `$PROFILE`，若文件不存在会自动新建）：
   ```powershell
   if (!(Test-Path $PROFILE)) { New-Item -ItemType File -Path $PROFILE -Force }
   Add-Content -Path $PROFILE -Value 'fnm env --use-on-cd --shell powershell | Out-String | Invoke-Expression'
   . $PROFILE
   ```
   安装并使用最新 Node 22 LTS（或改 `24` 装 Node 24 LTS；如需严格对齐旧机大版本就用 `22`）：
   ```powershell
   fnm install 22
   fnm default 22
   ```
2. **把 npm 全局包和缓存挪到 D 盘（沿用旧机省 C 盘空间的好习惯）**：
   ```powershell
   New-Item -ItemType Directory -Path "D:\node\node_global", "D:\node\node_cache" -Force | Out-Null
   npm config set prefix "D:\node\node_global"
   npm config set cache "D:\node\node_cache"
   # 国内加速（若长期开全局代理直连官方源可跳过下面这行）：
   npm config set registry https://registry.npmmirror.com
   ```
   将 `D:\node\node_global` 加入用户 `PATH`（确保全局安装的 CLI 可执行）：
   ```powershell
   $oldPath = [Environment]::GetEnvironmentVariable("Path", "User")
   if ($oldPath -notlike "*D:\node\node_global*") {
     [Environment]::SetEnvironmentVariable("Path", "$oldPath;D:\node\node_global", "User")
   }
   ```
3. **启用 `pnpm`（并兼容老项目需要的 `yarn`）**：
   ```powershell
   corepack enable
   # 或直接用 npm 全局装：npm install -g pnpm yarn
   ```
   *(若装了 `pnpm`，同样建议把 store 放到 D 盘：`pnpm config set store-dir D:\node\pnpm_store`)*

---

### 方式 B：按旧电脑传统方式直接装单版本 Node（最简单，不切换版本时选这个）

1. **安装 Node.js 22 LTS（或官方最新 LTS）**（如果 `winget` 慢，直接走官网下载 `.msi`）：
   - **渠道 1 · 官网安装包下载（推荐）**：
     - 打开 **https://nodejs.org/**，下载 **LTS（长期支持版）Windows Installer (`.msi`)**，双击安装时把安装路径改到 **`D:\node\nodejs\`** 即可。
   - **渠道 2 · `winget` 命令行安装**：
     ```powershell
     winget install OpenJS.NodeJS.LTS --source winget --accept-source-agreements --accept-package-agreements --location "D:\node\nodejs"
     ```
2. **设置 D 盘全局路径与缓存**（执行方式 A 第 2 步的三条 `npm config set` 命令 + 把 `D:\node\nodejs\node_global` 加进 User `PATH`）。
3. **按需补装旧机全局工具**：
   - 如老项目确实要用 Yarn v1：`npm install -g yarn`
   - ⚠️ 如非维护极老的脚手架教程，**不要**再装 `create-react-app`，也**不需要**拷旧的 `.yarnrc` / `.vuerc` / `NODE_PATH`。

---

## 四、新电脑验收标准

在新的 PowerShell 窗口依次执行：
```powershell
node -v
npm -v
npm config get prefix
npm config get cache
npm config get registry
pnpm -v   # 若启用了 pnpm
```
**通过标准**：
1. `node -v` 输出 `v22.x.x`（或你选定的 LTS 版本）；
2. `npm config get prefix` 与 `cache` 指向 `D:\node\...`（不再堆在 C 盘 `AppData`）；
3. `npm config get registry` 为官方源或 `https://registry.npmmirror.com/`（不含已停服的 `npm.taobao.org`）；
4. `pnpm -v`（或 `yarn -v`）能正常打印版本号且无权限/脚本执行报错。
