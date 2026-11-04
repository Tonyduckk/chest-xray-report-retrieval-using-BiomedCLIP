# 把这个 project 上传到 GitHub

只上传 `project`，不要把上层整个 `COMP4471` 或学期文件夹上传。目前上层学期目录有 `.git`，而 project 没有独立仓库，因此下面先在 project 内建立独立仓库。所有命令都在 PowerShell 中执行，不涉及训练。

## 1. 确认要上传什么

上传：4 本 Notebook、`retrieval/` 源代码、`requirements.txt`、Markdown 指南、`figures/` 中的模型图和 `.gitignore`。

保留本地：`dataset/` 数据集、根目录 `models/` 中下载的权重、`outputs/` 中的特征和结果、`external/` 中下载的第三方源码、Python 环境。已经写好的 `.gitignore` 会排除这些文件。

注意两个 models 目录的区别：根目录 `/models/` 存模型权重，不上传；`retrieval/models/` 存自己的 Python 源码，需要上传。图表 PNG/SVG 可以上传，没有全局忽略图片。

数据获取方式见 [下载说明](download_links_zh.md)。别人下载你的代码后，再自行下载数据和权重；GitHub 仓库不包含这些文件。

## 2. 在 GitHub 网站建立空仓库

1. 登录 GitHub，打开 [新建仓库页面](https://github.com/new)。
2. Repository name 可以填写 `chest-xray-report-retrieval`。
3. 课程进行中可以先选择 **Private**；需要分享时邀请 TA 或组员。
4. 先不要让 GitHub 自动创建 README、.gitignore 或 license，以便得到空的远程仓库，直接接收本地首次提交。这是为了简化上传步骤，不是建议项目没有许可证。
5. 点击 **Create repository**，复制页面显示的 HTTPS 地址，类似 `https://github.com/你的用户名/chest-xray-report-retrieval.git`。

**MIT 可以使用。**如果你希望允许别人使用、修改和分发自己的项目代码，可以在本地 project 根目录添加 `LICENSE`，采用 [MIT 原文](https://choosealicense.com/licenses/mit/)，填写年份和版权所有者，再与代码一起提交。MIT 也允许商业使用，要求保留版权与许可声明。数据集、下载的模型权重及第三方代码仍遵守各自的许可证，不会自动改成你项目的 MIT。

## 3. 在 project 内建立独立的本地仓库

打开 PowerShell，逐行执行：

```powershell
Set-Location 'D:\UST\2026Fall\COMP4471\project'
git init -b main
git rev-parse --show-toplevel
```

最后一行必须显示 `D:/UST/2026Fall/COMP4471/project`。如果显示学期或课程目录，就先检查所在目录，不要继续添加文件。

## 4. 添加文件并检查清单

```powershell
git add .
git diff --cached --stat
git status
```

`git add` 表示把文件放入本次提交清单，不是上传。清单应该包含源码、Notebook、文档和图表；不应该出现 dataset、模型权重、特征缓存或其他课程作业。

可以额外确认排除规则：

```powershell
git check-ignore dataset/indiana_reports.csv models/chexbert.pth
git ls-files retrieval/models/biomedclip.py
```

前一条应列出两个被忽略的路径；后一条应列出需要上传的模型源码。

## 5. 提交，再连接 GitHub 上传

```powershell
git commit -m "Add chest X-ray report retrieval project"
```

如果 Git 提示缺少用户名或邮箱，在当前仓库设置一次，再重新执行 commit：

```powershell
git config user.name "你的名字或GitHub用户名"
git config user.email "你在GitHub使用的提交邮箱"
```

邮箱可以使用 GitHub Settings → Emails 中提供的 noreply 邮箱。这里不使用 `--global`，只影响这个项目。

把下一条命令的 URL 换成第 2 步创建的真实仓库地址：

```powershell
git remote add origin "https://github.com/你的用户名/chest-xray-report-retrieval.git"
git push -u origin main
```

首次上传按提示完成 GitHub 身份验证。推送成功后刷新 GitHub 仓库页面，就能看到文件和 README。

## 6. 后续修改如何更新

仍在 project 目录逐行执行：

```powershell
git status
git add .
git diff --cached --stat
git commit -m "Describe the changes made"
git push
```

每次 commit 的文字简要说明本次改动，例如 `Document the two-view experiment plan`。不需要每次重新 init 或添加 origin。

## 当前准备状态

已添加排除规则，并把项目文档中的本地文件链接改成相对链接，便于 GitHub 展示。尚未为你初始化独立仓库、创建 GitHub 仓库、提交或推送；这些步骤按上面的命令完成。

官方说明：[上传本地项目](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)、[忽略文件](https://docs.github.com/en/get-started/git-basics/ignoring-files)。
