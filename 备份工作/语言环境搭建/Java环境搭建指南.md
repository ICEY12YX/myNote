# Java (JDK) 环境搭建指南（Windows 11 新电脑）

> [!INFO] 备份产物位置（编码端导出）
> 旧机快照明细位于移动硬盘：`H:\PC_Migration_202612\02_Dev_And_AI\Java_JDK\system_snapshot.txt`（新机盘符记为 `<BACKUP>:\`）
> - 因 JDK 属于标准运行环境，**未备份旧机已安装程序本体**，新电脑按本指南直接安装即可。

---

## 一、旧电脑真实设置快照（还原基准）

| 项目 | 旧电脑实际配置 |
| :--- | :--- |
| **JDK 版本** | Oracle `jdk1.8.0_291`（`javac 1.8.0_291`，位于 `C:\Program Files\Java\jdk1.8.0_291`） |
| **独立 JRE** | Oracle `jre1.8.0_351`（`java 1.8.0_351`，位于 `C:\Program Files\Java\jre1.8.0_351`） |
| **环境变量** | 系统变量 `JAVA_HOME=C:\Program Files\Java\jdk1.8.0_291` |
| **系统 `PATH`** | 含 `Oracle\Java\javapath`、`jdk1.8.0_291\bin`、`jdk1.8.0_291\jre\bin`（⚠️ 导致 `java` 是 351 而 `javac` 是 291） |
| **构建工具** | 无自定义 `.gradle` / Maven 配置 |

---

## 二、相比旧电脑的改进与技术变化建议

1. **推荐用免费开源的 Eclipse Temurin (Adoptium) 替代 Oracle JDK**
   - **背景变化**：Oracle 官网下载老版 JDK 8 现在需要注册登录 Oracle 账号，且部分新版本有商用授权限制。**Eclipse Temurin**（Adoptium 基金会官方发行版）与 Oracle JDK 完全兼容、免费开源、无需登录直接下 `.msi`。
2. **版本选择：JDK 8 仅作老项目兼容，新项目推荐 JDK 17 或 21 LTS**
   - **现状**：JDK 8（1.8）已有十余年历史，目前主流生态（Spring Boot 3+ 等）最低要求 **JDK 17**，最新长期支持版常用 **JDK 21 LTS**（或更新的 25 LTS）。
   - **建议**：若还需运行早年课设/老项目，装 **Temurin JDK 8**；若要写新 Java 项目，可以同时再装一个 **Temurin JDK 21**，在 IntelliJ IDEA 里可按项目随时切换版本。
3. **不要再单独装独立 JRE，修复 `java` 与 `javac` 版本不一致**
   - **旧机坑点**：Oracle 安装器把 `Common Files\Oracle\Java\javapath` 塞到 `PATH` 最前面，导致 `java`（1.8.0_351）和 `javac`（1.8.0_291）版本分裂。
   - **更好做法**：只装 **JDK**（JDK 内部已包含运行所需的完整环境，不需要单独装 JRE）；安装时勾选自动设置 `JAVA_HOME` 和 `PATH` 即可。

---

## 三、新电脑详细安装步骤

### 1. 下载并安装 JDK（官网渠道优先，`winget` 备选）

- **渠道 1 · 官网图形安装包（推荐，速度可控）**：
  1. 打开 Eclipse Adoptium 官方下载页：**https://adoptium.net/**
  2. 版本选择 **JDK 8 - LTS**（严格还原旧机）或 **JDK 21 - LTS**（推荐新版），系统选 `Windows`，架构选 `x64`，下载 **`.msi`** 安装包。
  3. 双击安装（路径默认或放到 `D:\Java\jdk-8` 等均可）：
     - ⚠️ **关键一步**：在安装选项界面（Custom Setup），点开 **`Set JAVA_HOME variable`** 和 **`Add to PATH`**，把这两项都选成 **“Will be installed on local hard drive”**（部分新版默认勾选 `Add to PATH`，注意把 `Set JAVA_HOME` 也勾上！）。
- **渠道 2 · `winget` 命令行一键安装（网络顺畅时使用）**：
  ```powershell
  # 还原旧机同大版本 JDK 8（可选改 21 安装 JDK 21）：
  winget install EclipseAdoptium.Temurin.8.JDK --source winget --accept-source-agreements --accept-package-agreements
  # 若还需同时装一个现代主力版本 JDK 21：
  # winget install EclipseAdoptium.Temurin.21.JDK --source winget --accept-source-agreements --accept-package-agreements
  ```
  *(注：如果你确实必须用 Oracle 原版 JDK 8，可在官网登录下载，但不推荐。)*

### 2. 检查与补全环境变量（若安装时已自动配置可跳过）

新开一个 PowerShell 窗口检查 `JAVA_HOME`：
```powershell
[Environment]::GetEnvironmentVariable("JAVA_HOME", "Machine")
```
若输出为空，按实际安装目录执行下面两行（以管理员 PowerShell 运行，示例路径按实际替换）：
```powershell
[Environment]::SetEnvironmentVariable("JAVA_HOME", "C:\Program Files\Eclipse Adoptium\jdk-8.0.514.1-hotspot", "Machine")
$p = [Environment]::GetEnvironmentVariable("Path", "Machine")
if ($p -notlike "*%JAVA_HOME%\bin*") {
  [Environment]::SetEnvironmentVariable("Path", "%JAVA_HOME%\bin;$p", "Machine")
}
```

---

## 四、新电脑验收标准

重新打开一个新的 PowerShell 窗口，依次执行：
```powershell
java -version
javac -version
echo $env:JAVA_HOME
```
**通过标准**：
1. `java -version` 与 `javac -version` 都能正常输出，且**主版本号与小版本号完全一致**（不再出现 351 对 291 的分裂）；
2. `$env:JAVA_HOME` 正确指向新安装的 JDK 根目录；
3. 在 IDEA 中新建/打开 Java 项目能自动识别到该 SDK 并编译运行 Hello World。
