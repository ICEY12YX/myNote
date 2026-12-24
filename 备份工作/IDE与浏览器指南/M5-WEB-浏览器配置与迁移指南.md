# M5-WEB：浏览器配置、扩展与书签迁移指南（Chrome & Edge）

> [!INFO] 备份文件放在哪里？
> 已备份至移动硬盘：`H:\PC_Migration_202612\03_Software_And_Sys\Browsers\`（新机盘符记为 `<BACKUP>:\`）
> - **`Chrome\`**（**70.61 MB**，175 文件）：
>   - `Bookmarks` / `Bookmarks.bak`（Chrome 书签原文件）
>   - `extensions_list.txt`（16 个已装商店扩展名称、版本与 ID 清单）
>   - `UnpackedExtensions\chrome-immersive-translate-1.32.10_14740_1650069747\`（本地解压版沉浸式翻译，**38.9 MB**）
>   - `LocalExtensionSettings\`（本地扩展设置数据，含 `easyScholar` 等规则）
> - **`Edge\`**（**10.61 MB**，35 文件）：
>   - `Bookmarks` / `Bookmarks.bak`（Edge 书签原文件）
>   - `extensions_list.txt`（6 个已装商店扩展清单）
>   - `LocalExtensionSettings\`（含 `篡改猴` Tampermonkey 本地脚本数据 `iikmkjmpaadaobahmlepeloendndfphd\`）
> - **另一本地未打包扩展**：`google-qr-sms-helper-v1.1.0` 已在 M5-11 备份至 `<BACKUP>:\PC_Migration_202612\03_Software_And_Sys\Installers_And_Portable\google_qr_sms\`
> - *(注：夸克浏览器 `M5-WEB-3` 已按用户要求跳过。)*

---

## 一、Google Chrome（旧机登录账号：`iceyyx1227@gmail.com` / `fanmian1227@gmail.com`）

### 1. 安装渠道（先确保代理已开启）
- **渠道 1 · 官网下载（推荐）**：**https://www.google.com/chrome**
- **渠道 2 · `winget` 命令行安装**：
  ```powershell
  winget install Google.Chrome --source winget --accept-source-agreements --accept-package-agreements
  ```

### 2. 还原书签与商店扩展（16 个）
1. **优先账号云同步**：开启代理（见 M5-05 `v2rayN` 或 M5-06 `Clash`）后，打开 Chrome 登录你的 Google 账号并开启同步，书签、密码及以下商店扩展会自动恢复：
   - 学术：`easyScholar`、`Google 学术搜索 PDF 阅读器`、`Google学术搜索按钮`
   - 开发：`React Developer Tools`、`Redux DevTools`、`Vue.js devtools`、`Leetcode helper by labuladong`
   - 效率/其他：`Google 翻译`、`Notion Web Clipper`、`书签侧边栏`、`Global Speed`、`Forest`、`Marinara`、`Tabby Cat`、`Chile y Limón`、`多彩的井字游戏`
2. **书签兜底恢复**（如果账号同步没拉下来）：先**彻底退出 Chrome**，在 PowerShell 执行：
   ```powershell
   $backup = "H:"  # 改成移动硬盘实际盘符
   Copy-Item "$backup\PC_Migration_202612\03_Software_And_Sys\Browsers\Chrome\Bookmarks" "$env:LOCALAPPDATA\Google\Chrome\User Data\Default\" -Force
   ```

### 3. ⚠️ 手动恢复 2 个本地“开发者模式”未打包扩展（同步不会带走它们！）
1. 将移动硬盘里的两个本地扩展目录复制到新电脑固定文件夹（例如 `D:\Browser_Extensions\`，不要放临时目录以免误删）：
   ```powershell
   $backup = "H:"
   $extDst = "D:\Browser_Extensions"
   New-Item -ItemType Directory -Path $extDst -Force | Out-Null
   robocopy "$backup\PC_Migration_202612\03_Software_And_Sys\Browsers\Chrome\UnpackedExtensions" $extDst /E /R:1 /W:1
   robocopy "$backup\PC_Migration_202612\03_Software_And_Sys\Installers_And_Portable\google_qr_sms" $extDst /E /R:1 /W:1
   ```
2. 打开 Chrome 地址栏输入 **`chrome://extensions/`** 回车；
3. 打开右上角 **`开发者模式`** 开关；
4. 点击左上角 **`加载已解压的扩展程序`**，分别选中：
   - `D:\Browser_Extensions\chrome-immersive-translate-1.32.10_14740_1650069747`（沉浸式翻译）
   - `D:\Browser_Extensions\google-qr-sms-helper-v1.1.0`

### 4. 恢复本地扩展配置（如 `easyScholar` 规则等）
待所有商店扩展同步装好后，**彻底退出 Chrome**，将本地扩展设置拷回：
```powershell
$backup = "H:"
robocopy "$backup\PC_Migration_202612\03_Software_And_Sys\Browsers\Chrome\LocalExtensionSettings" "$env:LOCALAPPDATA\Google\Chrome\User Data\Default\Local Extension Settings" /E /R:1 /W:1
```

---

## 二、Microsoft Edge（旧机登录账号：`1353479050@qq.com`）

### 1. 安装与登录
- Windows 11 系统**已自带 Microsoft Edge**（若需手动更新可去官网 **https://www.microsoft.com/edge** 或 `winget install Microsoft.Edge`）。
- 打开 Edge，登录微软账号 **`1353479050@qq.com`** 开启同步（国内直连即可），会自动恢复书签、密码及 6 个商店扩展（`篡改猴`、`侧边翻译`、`谷歌翻译`、`G-Translate`、`Translate Selected Text with Google`、`Google 文档的离线功能`）。

### 2. ⚠️ 恢复 `篡改猴`（Tampermonkey）用户脚本与书签兜底
等待云同步把 `篡改猴` 扩展装好后，**先彻底退出 Edge（确认任务管理器无 `msedge.exe` 残留）**，执行以下还原命令：
```powershell
$backup = "H:"  # 改成移动硬盘实际盘符
$edDst  = "$env:LOCALAPPDATA\Microsoft\Edge\User Data\Default"

# 1. 恢复扩展本地配置（核心是篡改猴脚本数据 iikmkjmpaadaobahmlepeloendndfphd）
robocopy "$backup\PC_Migration_202612\03_Software_And_Sys\Browsers\Edge\LocalExtensionSettings" "$edDst\Local Extension Settings" /E /R:1 /W:1

# 2. （仅当账号未同步出书签时才执行下面这行兜底）
# Copy-Item "$backup\PC_Migration_202612\03_Software_And_Sys\Browsers\Edge\Bookmarks" $edDst -Force
```

---

## 三、新电脑验收标准

1. **Chrome**：书签栏完整恢复；`chrome://extensions/` 里商店扩展与 `沉浸式翻译`、`google-qr-sms` 全部启用无报错；`easyScholar` 在知网/Google Scholar 正常显示分区标签。
2. **Edge**：书签完整恢复；点击右上角 `篡改猴` 图标 → `管理面板`，确认原有油猴脚本列表完整且可正常运行。
