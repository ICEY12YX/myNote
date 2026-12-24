# C / C++ 环境搭建指南（Windows 11 新电脑）

> [!INFO] 备份产物位置（编码端导出 & 实包备份）
> 旧机实包与快照明细已备份至移动硬盘：`H:\PC_Migration_202612\02_Dev_And_AI\CPP_Toolchain\`（新机盘符记为 `<BACKUP>:\`）
> - **`mingw64_gcc15.1.0.zip`**（**213.27 MB**）：完整打包了旧机 `D:\MinGW\mingw64\`（共 13,731 个文件，解压约 704 MB，绿色免安装！）
> - **`cmake-4.1.0-rc3-windows-x86_64.msi`**（**33.53 MB**）：旧机保存的 CMake 安装包
> - **`system_snapshot.txt`**：GCC/G++/CMake 版本与系统 `PATH` 快照

---

## 一、旧电脑真实设置快照（还原基准）

| 项目 | 旧电脑实际配置 |
| :--- | :--- |
| **编译器 (MinGW-w64)** | `D:\MinGW\mingw64\bin`<br>具体构建：`gcc / g++ 15.1.0`（`x86_64-mcf-seh-rev0, Built by MinGW-Builds project`）+ `gdb` + `mingw32-make` |
| **构建工具 (CMake)** | `D:\cmake\bin`（`cmake 4.1.0-rc3`，由 `cmake-4.1.0-rc3-windows-x86_64.msi` 安装） |
| **系统 `PATH`** | Machine `PATH` 含 `D:\MinGW\mingw64\bin` 和 `D:\cmake\bin` |
| **旧 IDE（已淘汰未搬）** | `D:\Dev-Cpp`（内含极其古老的 GCC 4.6.2 / 4.8.1，未备份） |

---

## 二、相比旧电脑的改进与技术变化建议

1. **旧机的 `GCC 15.1.0` 非常新，直接解压硬盘备份包是最优解**
   - **现状**：你旧机里的 `D:\MinGW\mingw64` 是非常新的 **GCC 15.1.0**（支持最新 C++20/23 特性，MCF 线程模型 + SEH 异常处理），而且它**纯绿色便携、不写注册表**。
   - **建议**：直接用 H 盘里给你打包好的 `mingw64_gcc15.1.0.zip` 解压即可，**省去去海外站点翻几十个版本选线程模型/CRT 的麻烦**。
2. **彻底告别古老的 Dev-C++，改用 VS Code + MinGW-w64（或 Visual Studio / CLion）**
   - **旧机问题**：`D:\Dev-Cpp` 停留在 GCC 4.x 时代，不支持现代 C++ 标准，调试体验也差。
   - **更好做法**：平时刷题/小项目用 **VS Code + C/C++ 插件（或 `clangd`）** 配合解压好的 GCC 15.1.0；做大型 Windows 原生项目则用 **Visual Studio 2022/2026** 或 **JetBrains CLion**。
3. **CMake 可用备份的 `.msi`，但若联网顺畅建议装最新正式版（并可搭 `Ninja`）**
   - **旧机细节**：你留存的是 `4.1.0-rc3`（RC 候选测试版）。直接装备份包完全能用；如果想更稳，去 CMake 官网下载最新 **Stable 正式版**。
   - **提速小技巧**：中大型 CMake 项目可以把生成器从 `MinGW Makefiles` 换成 **`Ninja`**（编译并发速度明显更快）。
4. **若未来需要引入第三方 C/C++ 库（如 OpenCV、Boost、Eigen）**
   - 手动配 `.lib`/`.dll`/头文件路径极易踩坑，建议以后直接上 **MSYS2 (`UCRT64`)** 或 **`vcpkg`** 包管理器。

---

## 三、新电脑详细安装与还原步骤

### 第 1 步：还原 MinGW-w64 (`GCC 15.1.0`)

- **方式 A · 直接用移动硬盘已备份的绿色包（强烈推荐，最快最稳）**：
  1. 将 `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\CPP_Toolchain\mingw64_gcc15.1.0.zip` 解压到 **`D:\MinGW\`**（确保最终可执行文件在 `D:\MinGW\mingw64\bin\gcc.exe`，不要套两层 `mingw64\mingw64`）：
     ```powershell
     New-Item -ItemType Directory -Path "D:\MinGW" -Force | Out-Null
     Expand-Archive -Path "<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\CPP_Toolchain\mingw64_gcc15.1.0.zip" -DestinationPath "D:\MinGW" -Force
     ```
     *(也可以直接右键 zip 压缩包 → 全部提取到 `D:\MinGW`)*
  2. 将 `D:\MinGW\mingw64\bin` 加入系统（或用户）`PATH` 环境变量：
     ```powershell
     # 以下加入当前用户 PATH（不需要管理员权限；如需所有用户可用可改成 "Machine"）
     $oldPath = [Environment]::GetEnvironmentVariable("Path", "User")
     if ($oldPath -notlike "*D:\MinGW\mingw64\bin*") {
       [Environment]::SetEnvironmentVariable("Path", "$oldPath;D:\MinGW\mingw64\bin", "User")
     }
     ```
- **方式 B · 若压缩包遗失，官网下载渠道**：
  - GitHub 官方发布页（`niXman/mingw-builds-binaries`）：**https://github.com/niXman/mingw-builds-binaries/releases**
  - 在 Releases 资产列表挑选命名格式为 `x86_64-<版本号>-release-mcf-seh-ucrt-rt_v*.7z` 的压缩包，下载解压并把 `mingw64\bin` 加入 `PATH` 即可。

### 第 2 步：安装 CMake

- **方式 A · 直接用移动硬盘备份的安装包（最快）**：
  - 双击运行 `<BACKUP>:\PC_Migration_202612\02_Dev_And_AI\CPP_Toolchain\cmake-4.1.0-rc3-windows-x86_64.msi`；
  - 安装路径可设为 `D:\cmake\`，向导中**务必勾选 `Add CMake to the system PATH for all users`（或 current user）**。
- **方式 B · 官网下载最新正式版（推荐，替代 RC 测试版）**：
  - CMake 官网下载页：**https://cmake.org/download/**
  - 在 `Latest Release` 区域找到 **`Windows x64 Installer (.msi)`** 下载安装，同样记得勾选加入 `PATH`。
- **方式 C · `winget` 命令行备选**：
  ```powershell
  winget install Kitware.CMake --source winget --accept-source-agreements --accept-package-agreements
  ```

---

## 四、新电脑验收标准

重新打开一个新的 PowerShell 窗口，依次执行：
```powershell
gcc --version
g++ --version
gdb --version
cmake --version
```
并做一次真实编译测试（验证头文件与链接器完全正常）：
```powershell
cd $env:TEMP
' #include <iostream>
int main(){ std::cout << "CPP OK\n"; return 0; }' | Out-File -Encoding ascii test_cpp.cpp
g++ -std=c++20 test_cpp.cpp -o test_cpp.exe; .\test_cpp.exe
Remove-Item test_cpp.cpp, test_cpp.exe
```
**通过标准**：
1. `gcc` / `g++` 打印 `15.1.0`，`gdb` 与 `cmake` 均正常输出版本号；
2. 临时测试程序成功编译并在终端输出 `CPP OK`。
