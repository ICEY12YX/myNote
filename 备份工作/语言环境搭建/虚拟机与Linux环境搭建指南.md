# 虚拟机与 Linux 环境搭建指南（Windows 11 新电脑）

> [!INFO] 备份产物位置（编码端导出）
> 旧机快照明细位于移动硬盘：`H:\PC_Migration_202612\02_Dev_And_AI\Virtual_Machines\system_snapshot.txt`（新机盘符记为 `<BACKUP>:\`）
> - 本项按需迁移：如果你确定需要保留旧机里的 `D:\CentOS`（5.55 GB）或 `D:\Virtual Machines` Ubuntu（4.32 GB），直接整夹拷入移动硬盘 `05_Comms_And_Large\Virtual_Machines\` 即可；如果不确定的话，新电脑按本指南随时重装更轻量。

---

## 一、旧电脑真实设置快照（还原基准）

| 项目 | 旧电脑实际配置 |
| :--- | :--- |
| **WSL 状态** | 未安装 / 未启用 WSL |
| **虚拟机 1** | `D:\CentOS`（VMware `CentOS 7 64 位`，含 `s001~s006.vmdk` 与 `.vmx`，**5.55 GB**） |
| **虚拟机 2** | `D:\Virtual Machines`（VMware `Ubuntu 64 位`，含 `.vmem`/`.vmss`/`.vmdk`/`.vmx`，**4.32 GB**） |
| **系统镜像 ISO** | `D:\ubuntu\ubuntu-24.04.2-desktop-amd64.iso`（**6.05 GB**） |

---

## 二、这几年的技术变化与选型建议

1. **💡 Windows 11 上优先考虑原生 WSL 2，而非一上来就装 VMware**
   - **适用对比**：如果你用 Linux 主要是**跑命令行、写 Python/C++、配 Docker、连 VS Code 远程开发**，Windows 11 原生自带的 **WSL 2（Ubuntu）** 1 秒开机、和 Windows 硬盘互通、内存按需动态回收，比 VMware 轻快得多；
   - **什么时候才必须装 VMware**：需要**完整 Linux 桌面 GUI 界面**、做内核级/网络拓扑实验、或者要直接打开旧机备份出来的 `.vmx` 虚拟机快照。
2. **🎉 VMware Workstation Pro 已对个人用户完全免费！**
   - **重要变化**：2024 年 Broadcom 收购 VMware 后，正式宣布 **VMware Workstation Pro 个人使用完全免费**，不再需要购买许可证或找破解序列号，直接去 Broadcom 官网注册免费账号就能下载正版。
3. **⚠️ 不要再新装 CentOS 7（已停服）**
   - **重要变化**：CentOS 7 已于 **2024 年 6 月正式停止维护（EOL）**，官方软件源已下线。新电脑如果新装 Linux，强烈建议选 **Ubuntu 24.04 LTS**（或 Rocky Linux / AlmaLinux）。

---

## 三、新电脑详细安装与迁移步骤

### 路线 A：Windows 11 原生 WSL 2（推荐首选，跑开发与命令行最省心）

1. **一键安装 WSL 2 + Ubuntu 24.04 LTS**（以**管理员身份**打开 PowerShell 运行）：
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
   *(系统若提示重启电脑，重启后会自动弹出 Ubuntu 初始化窗口，让你设置 Linux 用户名和密码。)*
2. **（可选）把 WSL 虚拟磁盘从 C 盘迁到 D 盘（防止日后占满 C 盘）**：
   先设置好用户名退出 Ubuntu 后，在 PowerShell 执行：
   ```powershell
   wsl --shutdown
   New-Item -ItemType Directory -Path "D:\WSL\Ubuntu-24.04" -Force | Out-Null
   wsl --export Ubuntu-24.04 D:\WSL\ubuntu24.tar
   wsl --unregister Ubuntu-24.04
   wsl --import Ubuntu-24.04 D:\WSL\Ubuntu-24.04 D:\WSL\ubuntu24.tar --version 2
   Remove-Item D:\WSL\ubuntu24.tar
   ```
   *(迁移导入后默认以 root 登录，可通过 `ubuntu2404 config --default-user <你的用户名>` 改回普通用户。)*

---

### 路线 B：安装 VMware Workstation Pro + 新建或恢复旧虚拟机

#### 1. 下载并免费安装 VMware Workstation Pro
1. 打开 Broadcom 官方支持门户：**https://support.broadcom.com/**
2. 点击右上角 **Register** 用个人邮箱免费注册并登录。
3. 登录后顶部菜单进入 **Software** → **VMware Cloud Foundation** → 左侧 **My Downloads** → 搜索 **`VMware Workstation Pro`** → 选择 **Windows** 最新版本下载安装。
4. 安装过程按默认下一步即可（无需输入序列号，安装完成后选个人免费使用）。

#### 2. 情况一：直接恢复旧电脑的虚拟机（如果备份了 `D:\CentOS` 或 `D:\Virtual Machines`）
1. 将移动硬盘里的虚拟机文件夹复制到新电脑非系统盘（例如 `D:\Virtual Machines\Ubuntu\`）。
2. 打开 VMware Workstation Pro → **`File` → `Open`** → 选中文件夹里的 **`.vmx`** 文件。
3. 首次点击启动时，弹窗询问你是移动还是复制该虚拟机，**建议选择 `I Copied It`（我已复制该虚拟机）**，避免网卡 MAC / UUID 冲突。

#### 3. 情况二：新装一台干净的 Ubuntu 24.04 LTS 虚拟机
- **ISO 镜像来源**：使用旧机同款（若有备份 `ubuntu-24.04.2-desktop-amd64.iso`），或直接去官网下载最新 LTS 桌面版：**https://ubuntu.com/download/desktop**。
- 在 VMware 中点击 `Create a New Virtual Machine` → 选 `Installer disc image file (iso)` → 建议分配 **4 核 CPU / 8 GB 内存 / 40 GB+ 磁盘（存放在 D 盘）** 即可。

---

## 四、新电脑验收标准

- **若选路线 A（WSL 2）**：在 PowerShell 运行 `wsl -l -v`，能看到 `Ubuntu-24.04` 状态为 `Running`、VERSION 为 `2`；在 VS Code 安装 `WSL` 扩展后能顺利连接进入 Linux 工作区。
- **若选路线 B（VMware）**：打开 VMware 能正常启动目标虚拟机，且虚拟机内终端运行 `ping -c 3 baidu.com` 网络连通。
