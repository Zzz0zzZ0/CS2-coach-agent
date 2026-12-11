# V2 执行进度

更新于 2026-12-12 · [方案 1.0](PLAN.md) · 本地基准提交 `f017aa39ee4042e1662cba6e1cedc1a9c4fb3efd`

**当前状态**　3/15 项通过。A 阶段离线回归通过，详见 [逐局比对与 9 局首杀变化](ROUND_REGRESSION.md)。B1 缺真实 Milvus 验收，B2 正在推进。V1.1 尚未交付。

**下次开始时**　继续 B2。优先在隔离环境对最终版本重跑真实队列脚本，补充失败后显式重试的浏览器与真实队列联调。为未确认投递的文件设计可核对的回收流程，先验证迟到 Worker 与回收并发时不会误删或重复消费。补测真实拒绝、应答丢失和长录像，B1 使用独立 Milvus 集合验收后再做 B3。Docker Desktop 启动会拉起旧项目容器，避免操作默认队列和旧索引。

| 编号 | 准备验收的交付物 | 状态 | 证据或未完成原因 |
|---|---|---|---|
| A1 | 合成失败例、逐局回归入口、默认编码 | 通过 | 两例原版均失败，31 份采集通过，Windows 两种编码通过 |
| A2 | 统一窗口、事件去向、派生版本 | 通过 | 31/31、650 局、75 条已排除、9 局首杀变化、比分不变 |
| A3 | 空输入拒绝与分层核验 | 通过 | 422、直接调用、Worker、核验与历史读回离线测试通过 |
| B1 | 历史身份过滤、负例与正例 | 已实现待验证 | SQLite 副本 0 条、独立同图 8 条，向量与混合使用模拟，真实服务待验 |
| B2 | 任务生命周期与可用性提示 | 进行中 | 真实 Redis 和 Worker 已测过期、重复投递及中断。显式重试已做离线测试。未确认文件回收及更多联调待办 |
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

在仓库根目录、隔离的 Python 3.11 环境中执行，安装约束见 [离线验证说明](../OFFLINE_VALIDATION.md)。下面列出通用入口，具体运行记录见表后。前端干净安装在独立工作副本进行。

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
| 2026-12-12 · A1 | b714142，Python 3.11.15 | 合成案例与原版采集，显式 UTF-8 读取 | A1/red.log 两例原版失败。A1/original/summary.json 复现 22 份、47 局、75 条、9 局 | 用旧版记录校验新解析器 |
| 2026-12-12 · A2 | cbc8ea8，Windows | live-rounds-v1、排除原因与历史关联 | 初次 26/31，修正同 tick 重开和可选字段缺失后 31/31。见 [逐局记录](ROUND_REGRESSION.md) | 旧报告保留，B3 再切换索引 |
| 2026-12-12 · A3 | e03ace1，Windows | 校验输入和时间范围，分列本场核验与历史可用性 | A3/red.log 初始 12 项失败。修复后默认及 UTF-8 各 516 项通过，前端构建通过 | 无云端模型调用 |
| 2026-12-12 · B1 | 8d94327，SQLite 与模拟向量 | 来源哈希、比赛标识、版本、聚合成员和重试过滤 | B1/red.log 初始 3 项失败。B1/sqlite.log 中副本 9→0，三主题均未覆盖。2398722 对 2396950 第 2 图保留 8 条，三主题均覆盖 | 真实 Milvus 未测，过滤在候选截断后，可能少取。无哈希 JSON 仅按比赛标识核对 |
| 2026-12-12 · B2 | 35ffe29，Windows | 投递前落库、文件保护、Worker 心跳、轮询退避和本地监听 | B2/red.log 与 heartbeat-red.log 分别复现 3 和 2 项失败。最终两种编码各 528 项及 6 个子测试通过，均 1 条 Starlette 弃用警告。前端构建、Compose 配置通过 | Docker 引擎不可用，暂未验证真实队列、真实中断或线上向量服务 |
| 2026-12-12 · B2 续 | 2da218b，Windows，Redis 8.8.0，Celery 5.6.3 | 隔离队列验证、等待超时提示和失败快照重试 | 真实录像 14 局，过期读回、重复投递、终止 Worker 后状态通过。最终默认编码 531 项和 6 个子测试通过，前端构建通过 | 真实队列测试早于本轮重试代码，重试本身用模拟投递验证 |

### B2 真实队列与失败重试

在仓库根目录运行，需本地已有 `redis:latest` 镜像。脚本使用 FastAPI TestClient、独立 Redis 容器、随机回环端口、临时 SQLite 和独立 Celery solo 子进程。无密钥、无历史库、自动入库关闭。脚本会终止自建 Worker、清理隔离目录及测试容器。仅在 Docker Desktop 原本关闭时恢复关闭状态。

```powershell
docker desktop start
python -X utf8 -m scripts.check_worker_delivery output/tagnet/ct_independent_demos/2399384__de_nuke.dem
docker desktop stop
python -m pytest -q -ra --tb=short
npm --prefix frontend run build -- --outDir ../output/product_v2/B2/web2
```

- 本机日志在 `output/product_v2/B2/`。首轮 worker-1.log 通过核心断言，但退出时 Redis 订阅释放晚于容器停止。调整回收顺序后 worker-2.log 正常结束。首份上传先排队，再启动 Worker，10.12 秒完成含启动的 14 局处理，文件已清理。强制 Redis 结果过期后本地报告一致，原 ID 再次投递仍成功返回相同记录。第二份上传在解析中终止 Worker，61 秒后为 STALLED，测试阈值 60 秒。清理隔离目录前确认文件保留且无法重复认领。
- queue-red.log、retry-red.log 记录功能未实现时的失败。next.log 发现元数据仍为 JSON 字符串，修正后 next-final.log 为 531 项通过、6 个子测试通过、1 条 Starlette 弃用警告。上次双编码结果对应 35ffe29。
- 仅允许对有完整输入快照的 FAILURE 新建重试。输入哈希不符、正在运行、疑似中断、已成功或已有未确认重试均拒绝。新记录通过 retry_of 关联原记录，不继承知识入库审批。解析前失败且没有快照时需要重新上传。重试可能有新的模型用量，页面提交前提示。长时间未接收仅显示 QUEUE_DELAYED，不释放任务所有权。

### 前轮复核入口

表内日志路径相对 `output/product_v2/`。A1、A2 实测命令见 [回合归属回归记录](ROUND_REGRESSION.md)。本次虚拟环境由 uv 管理，环境内没有 pip 模块，改用 uv 检查 148 个已安装包，兼容性通过。以下命令假定已激活该环境。

```powershell
uv pip check
python -X utf8 -m scripts.check_history_identity --demos output/tagnet
python -m pytest -q test_uploads.py test_analysis_runs.py test_worker_lifecycle.py --tb=short
python -m pytest -q -ra --tb=short
python -X utf8 -m pytest -q -ra --tb=short
npm --prefix frontend run build -- --outDir ../output/product_v2/B2/web
docker compose config -q
```

- B2/default.log、B2/utf8.log 为本轮全量输出，包含本机已有的未跟踪研究测试。远端干净检出可能收集不同数量的测试。
- [上传测试](../../test_uploads.py) 注入拒绝、应答丢失、限额、先完成后应答、应答丢失后消费和重复投递。使用模拟解析器和本地 Worker 函数，实际 SQLite 持久化。状态不明的文件不按超时直接删除。
- Playwright CLI 在本地静态构建上使用模拟 API。图谱不可用、投递未确认、暂停期间无新请求、恢复后疑似中断、完成后停止轮询均已观察。本机证据在 `output/playwright/v2b2/` 下的 `server.py`、`poll.log`、`stalled.yml`、`done.yml`。尚未覆盖真实服务浏览器全流程。
- 单份上传暂定 1 GiB，可配置 `MAX_DEMO_BYTES`。检查发生在框架解析 multipart 后、交给队列前。Worker 每 15 秒更新记录，`RUN_STALE_SECONDS` 默认 180 秒，最小 60 秒，仅改变显示。真实长录像运行后再校准。API 默认 127.0.0.1 端口 8001，Compose 映射也限本机。

## 变更与候选项

当前没有偏离方案的变更。新增记录注明日期、来源、原因、影响、旧判据与新判据。候选项与执行中任务分开记录。
