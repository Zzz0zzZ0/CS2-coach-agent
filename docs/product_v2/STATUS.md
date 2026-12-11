# V2 执行进度

更新于 2026-12-12 · [方案 1.0](PLAN.md) · 本地基准提交 `f017aa39ee4042e1662cba6e1cedc1a9c4fb3efd`

**当前状态**　方案与录像基线已经建立。产品开发 0/15 项通过。下一项为 **A1**。

**下次开始时**　先看 `git status -sb` 和未跟踪文件，核对 [31 份基线](baseline_20261212.csv)。读 `test_parser_service.py`、`test_metrics.py` 和 `test_report_verification.py`，为 2396595 R12 与 2398722 R6 写两个合成回归例，保存原版失败记录。再建立真实录像比对入口。测试捕捉到错误后接 A2。

| 编号 | 准备验收的交付物 | 状态 | 证据或未完成原因 |
|---|---|---|---|
| A1 | 合成失败例、逐局回归入口、默认编码 | 待开始 | 已有逐录像摘要，缺可复用回归入口 |
| A2 | 统一窗口、事件去向、派生版本 | 待开始 | 需 A1 |
| A3 | 空输入拒绝与分层核验 | 待开始 | 上轮空输入仍通过 |
| B1 | 历史身份过滤、负例与正例 | 待开始 | 改名副本曾命中 9 条 |
| B2 | 任务生命周期与可用性提示 | 待开始 | 已有故障记录 |
| B3 | V1.1 新旧索引切换与回归 | 待开始 | 需 A、B1、B2 |
| C1 | 三模式专属报告与兼容字段 | 待开始 | 三种正文目前相同 |
| C2 | 来源、分母、对象的核验 | 待开始 | 需 C1 |
| D1 | 数据清单和跨库对齐 | 待开始 | 研究脚本仍在工作区 |
| D2 | 两图六条件统计 | 待开始 | 需 D1 |
| D3 | 只读索引、明细及重算 | 待开始 | 需 C2、D2 |
| E1 | 对照页、时间线、地图视图 | 待开始 | 需 C、D |
| E2 | 收藏、反馈、训练任务与恢复 | 待开始 | 需 E1 |
| F1 | 分环境验收报告 | 待开始 | 需 A 至 E |
| F2 | 交付文档、版本切换和回退演练 | 待开始 | 需 F1 |

状态取值为待开始、进行中、已实现待验证、阻塞、通过。每次更新同步修改顶部的数量、当前任务和下一步。任务涉及多个环境时逐项填写，未验证部分不能计为通过。

## 工作区基线

- [录像清单](baseline_20261212.csv) 在上轮逐录像表前增加 SHA-256。按文件名关联上轮记录，本次对本地原文件计算内容哈希。原表位于 `output/project_review_20261212/evidence/rounds.csv`，SHA-256 为 `f0fb8cab19befdf82695a64d26cbf6fb9bd80b47c7d98601290c749f583135c1`。新清单没有打包录像。后续以哈希匹配，不依赖绝对路径和文件名。
- 原表末六列仅给出每份录像的第一个异常示例。总数为 650 局，47 局受影响，75 条提前事件。9 局首杀队伍变化来自内存过滤后的对比，不能当作代码已修复。
- 上轮本地证据保存在 `output/project_review_20261212/`，此目录被 Git 忽略。使用 `evidence/control.log`、`positive.log`、`api.log`、`stats.txt` 和 `replay.json` 分别核对重复来源、独立录像、异常路径、已有回测和论文缓存。目录缺失时使用方案所列案例重建，旧结果与新验证分开。
- 上轮 Python 3.11.15 默认编码收集失败，UTF-8 下 484 项通过、7 项跳过，补装 PyTorch 后 492 项通过。不能要求新版本恰好为这个数量。上轮前端构建通过，真实队列、Milvus、云模型和浏览器全流程未验收。
- 保护原有 9 个未跟踪文件。包括 `scripts/` 下的 `audit_stier_rows.py`、`repair_stier_bombsites.py`、`patches/awpy-2.0.2-bombsite.patch`、`run_ct_place_change.py`、`run_ct_roster_backtest.py`、`run_ct_scouting_pilot.py`、`run_ct_stier_pilot.py`、`train_ct_scouting_graph.py` 和根目录的 `test_stier_bombsite_repair.py`。D1 逐一记录归属及复现条件，禁止批量覆盖。

## 验收命令与记录

在仓库根目录、隔离的 Python 3.11 环境中执行，安装约束见 [离线验证说明](../OFFLINE_VALIDATION.md)。下面列出现有入口。新回归脚本与浏览器测试在对应任务建立后补充实测命令。前端干净安装在独立工作副本进行。

```powershell
git status -sb
git rev-parse HEAD
python -m pip check
python -m pytest -q test_parser_service.py test_metrics.py test_report_verification.py
python -m pytest -q -ra
python -X utf8 -m pytest -q -ra
npm --prefix frontend ci
npm --prefix frontend run build
docker compose config -q
```

运行证据另存 `output/product_v2/<任务编号>/<运行编号>/`。在本文件保留必要摘要与复现命令，避免把只有本机能读到的路径作为唯一记录。记录格式如下。

| 日期与任务 | 代码版本与环境 | 改动或验证 | 实测结果与证据 | 剩余事项及下一步 |
|---|---|---|---|---|
| 2026-12-12 · 准备 | f017aa3 工作区，Windows | 制定方案，计算本地 Demo 哈希，核对原表 | 31 份不同内容，六图 650 局，见基线 CSV | 尚未修改业务代码。下一项 A1 |

## 变更与候选项

当前没有偏离方案的变更。新增记录注明日期、来源、原因、影响、旧判据与新判据。候选项与执行中任务分开记录。
