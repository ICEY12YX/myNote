# Git 与 SSH 环境搭建指南（Windows 11 新电脑）

> [!INFO] 备份产物位置（编码端导出）
> - **Git 非敏感配置（M3-06）**：`H:\PC_Migration_202612\02_Dev_And_AI\Git_Config\`（新机盘符记为 `<BACKUP>:\`）
>   - `user_.gitconfig`：旧机全局 Git 配置
>   - `id_ed25519.pub`、`id_rsa.pub`：仅公钥（可安全查看）
>   - `user_.bash_profile`（仅作参考，含旧 Miniconda 残余路径，**不建议拷回新机**）、`user_.bash_history`、`system_snapshot.txt`
> - **SSH 私钥与主机指纹（M3-07，高敏）**：`H:\PC_Migration_202612\04_Secrets_Encrypted\ssh\`
>   - 含 `id_ed25519` / `id_ed25519.pub`（2022-10-08，绑定 `1353479050@qq.com`）、`id_rsa` / `id_rsa.pub`（2025-05-20）、`known_hosts`
>   - ⚠️ **安全提示**：当前以明文暂存在 `04_Secrets_Encrypted\ssh\` 中，后续在 **M6** 统一做加密保护（当前本地已检出装有 Bandizip）。

---

## 一、旧电脑真实设置快照（还原基准）

| 项目 | 旧电脑实际配置 |
| :--- | :--- |
| **Git 版本** | `git version 2.38.0.windows.1`（安装目录在 `D:\git`） |
| **Git 全局身份** | `user.name=ICEYYX`<br>`user.email=1353479050@qq.com` |
| **其他全局参数** | `core.autocrlf=false`<br>`http.sslverify=true`<br>`safe.directory=F:/University/DEEP_LEARNING`、`F:/University/LAB/DEEP_LEARNING` |
| **SSH 密钥对** | 1. **`id_ed25519`**（主推 Ed25519，注释 `1353479050@qq.com`）<br>2. **`id_rsa`**（RSA 密钥，2025-05 生成，注释 `叶馨@DESKTOP-90PICQ9`） |
| **GitHub 用法** | 你的 `myNote`、`first-repo` 等仓库均配置了 `git@github.com:ICEY12YX/...` SSH 远程地址 |

---

## 二、相比旧电脑的改进与安全建议

1. **升级到新版 Git for Windows（旧机 2.38 偏老）**
   - 旧机是 2022 年的 `2.38.0`，新版（`2.56+`）修复了多项安全漏洞，且默认集成最新 **Git Credential Manager (GCM)**（HTTPS 克隆私有库时可自动唤起浏览器登录）。
2. **不要把旧的 `.bash_profile` 拷回新电脑**
   - 已查明旧机 `C:\Users\yexin\.bash_profile` 里只有一条指向已不存在的 `/D/miniconda/miniconda/Scripts/conda.exe` 的旧记录，新机不需要它。
3. **关于 `core.autocrlf` 与 `safe.directory`**
   - **换行符**：旧机设了 `core.autocrlf=false`（按原样提交，不自动把 LF 改成 CRLF），适合同时跑 Linux/Windows 深度学习代码，建议新机继续保留 `false`。
   - **`safe.directory`**：旧机两条 `F:/University/...` 是针对旧盘权限加的；新电脑重新从你账号下创建或克隆的目录默认不会触发限制，不必照搬旧路径（如以后从移动硬盘直接读仓库报错再按提示加）。
4. **SSH 密钥策略：直接搬运 vs 新机重生成（二选一）**
   - **方案 1 · 最省事（直接还原 `.ssh`）**：把备份的 `id_ed25519` / `id_rsa` 拷回新电脑 `C:\Users\<新用户名>\.ssh\`，**立刻就能拉推 `ICEY12YX` 所有私有仓库**，不用去 GitHub 或服务器重新绑定公钥。⚠️ **Windows 还原私钥后必须锁定文件权限**，否则 SSH 会报错拒绝使用。
   - **方案 2 · 更安全（新机重生成 + 替换旧钥）**：如果旧电脑以后要出二手或转交他人，建议在新机用 `ssh-keygen -t ed25519` 重新生成一对密钥，添到 GitHub Settings → SSH and GPG keys 后，顺手把旧钥匙从 GitHub 撤销。

---

## 三、新电脑详细安装与配置步骤

### 第 1 步：下载并安装 Git for Windows（官网直下优先，`winget` 备选）

- **渠道 1 · 官网图形安装包（推荐，稳妥可控）**：
  1. 打开 Git 官方 Windows 下载页：**https://git-scm.com/download/win**
  2. 下载 **64-bit Git for Windows Setup** 安装包（若官网海外下载慢，也可去国内镜像或代理下载）。
  3. 双击安装（路径可改 `D:\Git\`），向导关键选项建议：
     - **Default branch name**：选 `Override the default branch name for new repositories` → 填 **`main`**（现代 GitHub 默认）；
     - **Adjusting your PATH**：选默认的 `Git from the command line and also from 3rd-party software`；
     - **Line ending conversions**：选 **`Checkout as-is, commit as-is`**（对应旧机的 `core.autocrlf=false`，也可装完用命令改）；
     - **Credential helper**：保留默认的 **Git Credential Manager**。
- **渠道 2 · `winget` 命令行一键安装**：
  ```powershell
  winget install Git.Git --source winget --accept-source-agreements --accept-package-agreements
  ```

### 第 2 步：配置 Git 全局信息（与旧机保持一致）

新开一个 PowerShell 窗口执行：
```powershell
git config --global user.name "ICEYYX"
git config --global user.email "1353479050@qq.com"
git config --global core.autocrlf false
git config --global http.sslverify true
git config --global init.defaultBranch main
```
*(若以后需要代理拉推 GitHub，例 Clash 端口 `7890`，可按需设置 `git config --global http.proxy http://127.0.0.1:7890`；使用 SSH 走 443 端口通常不用设 http.proxy。)*

### 第 3 步：恢复 SSH 密钥（按方案 1 直接还原，或按方案 2 重新生成）

#### 方案 1：直接还原旧机 `.ssh`（最快无缝衔接）
1. 将 `<BACKUP>:\PC_Migration_202612\04_Secrets_Encrypted\ssh\` 里的文件复制到新电脑 `C:\Users\<新用户名>\.ssh\`（若目标路径是加密压缩包请先解密）：
   ```powershell
   $sshDir = "$env:USERPROFILE\.ssh"
   New-Item -ItemType Directory -Path $sshDir -Force | Out-Null
   Copy-Item "<BACKUP>:\PC_Migration_202612\04_Secrets_Encrypted\ssh\*" $sshDir -Force
   ```
2. **必须执行：修复私钥 Windows 权限**（防止报 `Permissions for 'id_ed25519' are too open`）：
   ```powershell
   foreach ($key in @("$env:USERPROFILE\.ssh\id_ed25519", "$env:USERPROFILE\.ssh\id_rsa")) {
     if (Test-Path $key) {
       icacls $key /inheritance:r
       icacls $key /grant:r "$($env:USERNAME):R"
     }
   }
   ```
   *(注：如果你在迁移时还顺手设置了 `OpenSSH Authentication Agent` 自动启动，可按需开启服务：`Set-Service -Name ssh-agent -StartupType Automatic; Start-Service ssh-agent`)*

#### 方案 2：若选择在新电脑重生成密钥
```powershell
ssh-keygen -t ed25519 -C "1353479050@qq.com"
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" | Set-Clipboard
```
打开 GitHub → `Settings` → `SSH and GPG keys` → `New SSH key` 粘贴公钥即可。

---

## 四、新电脑验收标准

在新的 PowerShell 窗口依次执行：
```powershell
git --version
git config --global --list
ssh -T git@github.com
```
**通过标准**：
1. `git --version` 输出新版版本号（如 `2.56.x`）；
2. `git config --global --list` 显示 `user.name=ICEYYX`、`user.email=1353479050@qq.com`、`core.autocrlf=false`；
3. `ssh -T git@github.com`（首次连接会问 `yes/no`，输入 `yes`）返回：
   `Hi ICEY12YX! You've successfully authenticated, but GitHub does not provide shell access.`
4. 任选一个带 SSH 远程地址的仓库（如 `myNote`）执行 `git fetch` 无报错。
