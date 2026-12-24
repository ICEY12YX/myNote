# MySQL 与 Navicat 环境搭建指南（Windows 11 新电脑）

> [!INFO] 备份产物位置（编码端导出）
> 旧机快照明细位于移动硬盘：`H:\PC_Migration_202612\02_Dev_And_AI\MySQL_Navicat\system_snapshot.txt`（新机盘符记为 `<BACKUP>:\`）
> - `MySQL80` 服务及早年课程库（`android`、`jsp`、`sjk`~`sjk4`、`sourcemanager`、`test01`，最后修改 2021–2023 年）默认未导出 `.sql`；如需保留请先在旧机用 `mysqldump` 导出后再迁移。

---

## 一、旧电脑真实设置快照（还原基准）

| 项目 | 旧电脑实际配置 |
| :--- | :--- |
| **MySQL 服务端** | `MySQL Server 8.0.17`（服务名 `MySQL80`，开机自启，端口 `3306`）<br>安装包：`D:\mysql\mysql-installer-community-8.0.17.0.msi`（393.36 MB） |
| **数据目录** | `C:\ProgramData\MySQL\MySQL Server 8.0\Data`（含 2021–2023 年 8 个自建库） |
| **客户端工具** | `D:\Navicat 15 for MySQL`（265.8 MB）与 `D:\mysql\Navicat-64`（v12.1.20） |

---

## 二、新旧安装方式对比与建议

1. **MySQL 安装：推荐官网新版 8.0 / 8.4 LTS（或 Docker），但保留旧机 MSI 装法**
   - **旧机方式**：用 `mysql-installer-community-*.msi` 本机直接安装并注册 `MySQL80` Windows 服务。优点是直观、开箱即用；缺点是默认开机自启常驻后台吃内存，且早年 8.0.17 版本偏老。
   - **新方式建议**：
     - 仍装本机服务的话，建议直接上官方最新 **MySQL 8.4 LTS（或 8.0 最新版）**，并**把 Windows 服务改成“手动启动”**，写代码要用时再开，省电省内存；
     - 如果以后常用容器/多版本数据库，也可以用 **Docker** 一条命令起 MySQL（随用随关、不污染宿主机）。
2. **数据库客户端：推荐官方免费正版（Navicat Lite / DBeaver），也兼容旧机习惯**
   - **技术变化**：Navicat 官方已推出**个人/学习免费版 `Navicat Premium Lite`**（界面和你熟悉的 Navicat 12/15 几乎一致，基础建表/查询/导入导出完全够用）；或者用开源免费的 **`DBeaver Community`**（支持几十种数据库，社区极活跃）。
   - **旧机方式保留**：如果你习惯了旧机手里那套安装包且确定要用，也可保留 `D:\mysql\Navicat-64` 或 `D:\Navicat 15 for MySQL`，并提前在旧 Navicat 里通过 `文件 → 导出连接 (.ncx)` 把本地连接参数导出来。

---

## 三、新电脑详细安装与还原步骤

### 第 1 步：安装 MySQL 服务端（3 种方式任选）

#### 方式 A · 新版官方安装（推荐，延续旧机体验且版本安全）
- **渠道 1 · MySQL 官网下载图形安装包（推荐）**：
  1. 打开官网下载页：**https://dev.mysql.com/downloads/server/** （页面选择 **MySQL Community Server 8.4 LTS** 或 **8.0**，系统选 `Microsoft Windows`，下载 **Windows (x86, 64-bit), MSI Installer**；若官网引导去 MySQL Installer，同样下最新版 `.msi`）。
  2. 安装向导要点：
     - 安装类型选 **`Server only`** 或 **`Custom`**（可把程序路径改到 `D:\MySQL\`，数据目录保留或放到 `D:\MySQL\Data`）；
     - 端口保持默认 **`3306`**；
     - 设好 `root` 密码（记牢！）；
     - Windows Service 页：**建议取消勾选 “Start the MySQL Server at System Startup”**（改为手动按需启动，避免平时后台白占内存）；
     - *(仅当需要连接 10 年前的极老 Java 驱动时，在认证方式 Authentication Method 页选 Legacy；现代项目一律保持默认的 `caching_sha2_password` 即可。)*
- **渠道 2 · `winget` 命令行安装**：
  ```powershell
  winget install Oracle.MySQL --source winget --accept-source-agreements --accept-package-agreements
  ```
- **加 `mysql` 到 `PATH`（方便终端直接敲 `mysql` 命令）**：把 `C:\Program Files\MySQL\MySQL Server 8.4\bin`（按实际安装路径）加入用户或系统 `PATH`。

#### 方式 B · 完全复刻旧电脑（8.0.17 原版安装包）
- 若你从旧机带走了 `D:\mysql\mysql-installer-community-8.0.17.0.msi`：直接双击运行该 `.msi` 按上面同样向导安装即可（与旧机 `安装步骤.jpg` 一致）。

#### 方式 C · 现代容器化用法（可选，如果以后新电脑装了 Docker / WSL）
```powershell
docker run -d --name mysql8 -p 3306:3306 -e MYSQL_ROOT_PASSWORD=你的密码 -v D:\mysql_data:/var/lib/mysql mysql:8.4
```

*(小技巧：若按方式 A/B 装了本地服务且设为手动启动，平时要用时以管理员 PowerShell 运行 `net start MySQL80` 启动，用完 `net stop MySQL80` 关闭。)*

---

### 第 2 步：导入旧库数据（仅当你在旧机导出了 `.sql` 才需要）
若你在旧机用 `mysqldump` 导出了 `.sql` 备份，在新电脑连接本地 MySQL 后导入：
```powershell
mysql -u root -p < "<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\MySQL_Navicat\backup.sql"
```

---

### 第 3 步：安装数据库可视化客户端（新旧任选）

- **新方式 1 · Navicat Premium Lite（官方免费，无缝衔接操作习惯）**：
  - 官网下载：**https://www.navicat.com/** （导航找到 **Navicat Premium Lite** 下载 Windows 版；也可在 Windows 自带 **Microsoft Store** 直接搜索 `Navicat Premium Lite` 安装）。
- **新方式 2 · DBeaver Community（开源免费全能）**：
  - 官网下载：**https://dbeaver.io/download/** （选 Windows installer `.exe`）。
- **旧机方式（若你选择沿用旧版）**：
  - 运行旧机保留的 `D:\mysql\Navicat-64` 或安装 `Navicat 15`；如有导出的 `.ncx` 连接配置文件，打开软件选 `文件 → 导入连接` 即可。

---

## 四、新电脑验收标准

在新的 PowerShell 窗口依次执行：
```powershell
# 若设成了手动启动，先以管理员启动服务：net start MySQL80
mysql --version
mysql -u root -p -e "SELECT VERSION(); SHOW DATABASES;"
```
**通过标准**：
1. MySQL 服务能正常启动且监听 `3306` 端口；
2. `mysql -u root -p` 成功登录并打印版本号；
3. Navicat / DBeaver 新建连接 `localhost:3306` 测试连接提示 `Connection Successful`。
