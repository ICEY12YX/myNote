# M4 - AI 工具与 Agent 还原指南（解码端 · 写给新电脑 Agent）

> [!IMPORTANT] 给新电脑 Agent 的接力前置规则
> 1. **必须先退出再覆盖（防 SQLite 锁死/损坏）**：
>    - 还原 Antigravity 数据前，**务必让用户先彻底退出新电脑的 Antigravity**（否则运行中的 `conversation_summaries.db` 与 `.db-wal` 会把刚拷进去的历史记录冲掉或报文件占用）。若你就是正在新电脑里指导用户的 Antigravity Agent，请让用户**复制下方 PowerShell 脚本 → 关闭 Antigravity → 在独立 PowerShell 窗口运行脚本 → 重新打开 Antigravity**。
>    - 还原 Codex 数据前，同样先确保新电脑没有正在运行的 Codex 桌面端或 CLI 进程。
> 2. **敏感凭据位置说明**：
>    - Codex 的 `auth.json`、`.env`、`cap_sid` 存放在 `<BACKUP>:\PC_Migration_202612\04_Secrets_Encrypted\codex_secrets\`（若在 M6 阶段已打包加密，请先按 M6 说明解密后再拷回）。
>    - Antigravity 的 `config\plugins\gslides\` 内含 Google Slides 插件授权文件，若新电脑上提示过期，重新授权登录一次即可。
> 3. **旧机终态补同步提醒**：
>    - 打包 `antigravity_core` 和 `brain` 时，旧电脑的 Antigravity 正在运行本次迁移对话。建议用户在**彻底关闭旧电脑 Antigravity 后**，跑文末附录的“终态补同步命令”把最后几轮对话刷进移动硬盘。

---

## 一、备份源路径 ↔ 新电脑目标路径映射表

*(新电脑移动硬盘盘符记为 `<BACKUP>:`，旧机为 `H:`；新电脑用户目录为 `$env:USERPROFILE`，即 `C:\Users\<新用户名>`)*

| 工具 | 备份源路径（移动硬盘内） | 体积 | 新电脑还原目标路径 | 包含内容与特殊说明 |
| :--- | :--- | :--- | :--- | :--- |
| **Antigravity 核心库** | `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity\antigravity_core\` | 60.21 MB | `$env:USERPROFILE\.gemini\antigravity\` | `conversations\`、`conversation_summaries.db*`、`annotations\`、`chapter_titles\`、`plugin_data\`、`antigravity_state.pbtxt` 等 |
| **Antigravity Brain** | `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity\brain\` | 26.34 MB | `$env:USERPROFILE\.gemini\antigravity\brain\`<br>*(或放 D/E 盘再建 Junction 联接)* | 5 个历史对话的 plans / artifacts / logs 实体（旧机曾用 Junction 挂在 `E:\anti\antigravity_brain`） |
| **Antigravity 全局配置** | `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity\config\` | 0.13 MB | `$env:USERPROFILE\.gemini\config\` | `config.json`、`mcp_config.json`、`plugins\`、`projects\`、`sidecars\`（已剔除 `node_modules`） |
| **Gemini 桌面偏好** | `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity\gemini_app_prefs\` | < 1 KB | 仅作参考或按需拷回：<br>- `roaming_gemini_settings.json` → `$env:APPDATA\gemini\settings.json`<br>- `local_gemini_connected_folders.json` → `$env:LOCALAPPDATA\Gemini\connected_folders.json` | 可选参考 |
| **Codex 非敏感核心** | `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Codex\codex_core\` | 27.47 MB | `$env:USERPROFILE\.codex\` | `config.toml`、`.codex-global-state.*`、`skills\`、`memories_v2\`、`sessions\`、`thread_history_1.sqlite*`、`state_5.sqlite*` 等（已剔除 `.sandbox-bin`/`.tmp`/日志） |
| **Codex 敏感凭据** | `<BACKUP>:\PC_Migration_202612\04_Secrets_Encrypted\codex_secrets\` | 0.01 MB | `$env:USERPROFILE\.codex\` | `auth.json`、`.env`、`cap_sid`（与上面合并到同一目录） |

> *(注：Cherry Studio、`AppData\Roaming\Antigravity` 缓存、`AppData` 中 1.24 GB Codex 客户端缓存已按用户要求跳过，新电脑装最新版客户端重登即可。)*

---

## 二、新电脑详细还原步骤

### 第 1 步：先在新电脑安装好最新版客户端（先装、登录一次初始化空目录，再彻底退出）
1. 安装 **Antigravity**（并登录同一 Google 账号一次让它生成基础目录，然后**彻底退出软件**）。
2. 安装 **Codex**（OpenAI Codex 桌面端或 CLI；若使用 CLI，先在 M3 装好 Node.js 后安装）。同样确认目前没有 Codex 进程在运行。

### 第 2 步：还原 Antigravity 数据（在独立 PowerShell 中执行）

> [!TIP] `brain` 目录放 C 盘还是其他盘？
> - 只有 **26.34 MB**，**方案 A（直接放 C 盘实体目录）**最简单稳妥；
> - 只有当你希望继续把 `brain` 放在 `D:\` 或 `E:\` 省 C 盘空间时，才用 **方案 B（重建 Junction 联接）**。

#### 方案 A：直接全部还原到 C 盘用户目录（推荐，最省心）
*(请先把下面第一行的 `<BACKUP>` 改成移动硬盘实际盘符，如 `H` 或 `E`)*
```powershell
$backup = "H:"   # <-- 改成移动硬盘在新电脑的实际盘符
$agSrc  = "$backup\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity"
$agDest = "$env:USERPROFILE\.gemini\antigravity"
$cfgDest = "$env:USERPROFILE\.gemini\config"

New-Item -ItemType Directory -Path $agDest, "$agDest\brain", $cfgDest -Force | Out-Null

# 1. 还原对话数据库、摘要、注解、插件数据
robocopy "$agSrc\antigravity_core" $agDest /E /R:1 /W:1

# 2. 还原 brain 实体目录（如果目标本来是联接，先手动删空旧目录再拷）
robocopy "$agSrc\brain" "$agDest\brain" /E /R:1 /W:1

# 3. 还原 .gemini\config（如旧机 projects\*.json 记录了旧盘符工作区，稍后在软件里重新打开新工作区即可）
robocopy "$agSrc\config" $cfgDest /E /R:1 /W:1
```

#### 方案 B：若仍想把 `brain` 放到 `E:\anti\antigravity_brain` 并建联接
1. 先按方案 A 复制第 1 步和第 3 步（跳过第 2 步）；
2. 将 `$agSrc\brain` 复制到 `E:\anti\antigravity_brain`；
3. 如果 `$env:USERPROFILE\.gemini\antigravity\brain` 已存在，先确认它是空的并删除，再在 PowerShell 执行：
   ```powershell
   cmd /c mklink /J "$env:USERPROFILE\.gemini\antigravity\brain" "E:\anti\antigravity_brain"
   ```

---

### 第 3 步：还原 Codex 数据与凭据（在独立 PowerShell 中执行）

*(若 M6 已把 `04_Secrets_Encrypted\codex_secrets` 加密，请先解密到临时目录或直接解压)*
```powershell
$backup = "H:"   # <-- 改成移动硬盘在新电脑的实际盘符
$cxSrc  = "$backup\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Codex\codex_core"
$cxSec  = "$backup\PC_Migration_202612\04_Secrets_Encrypted\codex_secrets"
$cxDest = "$env:USERPROFILE\.codex"

New-Item -ItemType Directory -Path $cxDest -Force | Out-Null

# 1. 还原核心配置、skills、memories、sessions、sqlite 库
robocopy $cxSrc $cxDest /E /R:1 /W:1

# 2. 还原登录与环境凭据（auth.json, .env, cap_sid）
Copy-Item "$cxSec\*" $cxDest -Force
```
> ⚠️ **还原后首次启动提示**：
> - `plugins/` 与 `.sandbox-bin/` 因为体积大未搬运，新电脑首次启动 Codex 时会自动重新拉取运行环境与官方插件（确保代理网络畅通即可）。
> - 如果打开旧线程时提示原本的工作区路径（例如旧电脑的 `E:\codex\windSpeedPredictionLearning`）在新电脑改了位置，在界面中重新打开对应新路径即可；或者检查 `$env:USERPROFILE\.codex\config.toml` 里的信任工作区路径配置。

---

## 三、新电脑验收标准

1. **Antigravity 验收**：
   - 重新打开 Antigravity，左侧对话列表能看到从旧电脑迁过来的 **5 个历史对话**（包括本次迁移对话记录）；
   - 随便点开一个旧对话，历史消息与关联的 artifacts/计划文档能正常加载，无缺失报错；
   - 发送一条新消息能正常回复。
2. **Codex 验收**：
   - 启动 Codex 桌面端或终端执行 `codex`，确认无需重新配置即可读取 `config.toml`、`skills` 和历史线程列表；
   - 若 `auth.json` 登录态已过期，用原账号重新登录刷新即可（不影响本地 `memories` 和 `thread_history`）。

---

## 附录：在旧电脑彻底退役前（关闭 Antigravity 后）跑一次终态补同步

由于打包本目录时 Antigravity 正处于运行状态，**彻底退出旧电脑 Antigravity 后**，在旧电脑 PowerShell 跑下面两行，可把本对话最后几轮内容也完整补进移动硬盘：
```powershell
robocopy "C:\Users\yexin\.gemini\antigravity\conversations" "H:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity\antigravity_core\conversations" /E /R:1 /W:1
Copy-Item "C:\Users\yexin\.gemini\antigravity\conversation_summaries.db*" "H:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity\antigravity_core\" -Force
robocopy "E:\anti\antigravity_brain" "H:\PC_Migration_202612\02_Dev_And_AI\AI_Tools\Antigravity\brain" /E /R:1 /W:1
```
