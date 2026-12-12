# V2 执行进度

更新于 2026-12-12 · [方案 1.0](PLAN.md) · 本地基准提交 `f017aa39ee4042e1662cba6e1cedc1a9c4fb3efd`

**当前状态**　11/15 项通过，2026-12-12 按用户要求暂停产品开发，功能提交 `f3dc7b1` 已推送至 main。A、B 的本地隔离验收见 [V1.1 结果与回退方式](V1_1.md)。C1、C2 已完成离线报告和浏览器验收。未切换默认服务，未对外发布。D1 的两图重叠样本已核对。D2 六项条件通过独立重算。D3 通过本地离线验收。**E1 进行中**，第 15 秒对照页已在本地浏览器验证。论文单独按[研究计划](../CT_PUBLICATION_ROADMAP.md)核读，产品样本不并入冻结评测。

**下次开始时**　先核对工作区和额度。继续 E1，先复现原跨场面板固定五队和 100 名选手的截断，补动态分页、快速切换测试。再独立核查 5、10、20 秒并补时间线，保持第 15 秒分母。地图授权和校准未确认前只展示地点。比赛先后缺少可靠证据，按方案只展示明确标明范围的历史库描述。Docker Desktop 上次关闭后的重启检查遇到残留套接字。恢复服务时保留旧容器和配置，使用隔离项目，不操作默认队列。

| 编号 | 准备验收的交付物 | 状态 | 证据或未完成原因 |
|---|---|---|---|
| A1 | 合成失败例、逐局回归入口、默认编码 | 通过 | 两例原版均失败，31 份采集通过，Windows 两种编码通过 |
| A2 | 统一窗口、事件去向、派生版本 | 通过 | 31/31、650 局、75 条已排除、9 局首杀变化、比分不变 |
| A3 | 空输入拒绝与分层核验 | 通过 | 422、直接调用、Worker、核验与历史读回离线测试通过 |
| B1 | 历史身份过滤、负例与正例 | 通过 | 真实 SQLite、Milvus 稠密、BM25 混合及叠加图谱，副本均为 0，独立同图分别 8、8、7、12 条 |
| B2 | 任务生命周期与可用性提示 | 通过 | 真实 Redis 与 Worker、长录像、故障注入、取消与浏览器重试，见 V1.1 记录 |
| B3 | V1.1 新旧索引切换与回归 | 通过 | 隔离索引构建和三进程切换回退通过，未修改默认配置 |
| C1 | 三模式专属报告与兼容字段 | 通过 | 两份真实 Demo 共 36 局，三模式固定本场事实，浏览器可选队伍、选手和回合，旧报告兼容 |
| C2 | 来源、分母、对象的核验 | 通过 | 图谱只读重算，独立分母、样本替换、篡改与缺失测试，见下文 |
| D1 | 数据清单和跨库对齐 | 通过 | 两图 11 份 Demo 的 227 局逐一核对，详见 [来源和口径](OPENINGS.md) |
| D2 | 两图六条件统计 | 通过 | 155 局六条件，204 组独立重算一致 |
| D3 | 只读索引、明细及重算 | 通过 | 只读索引、重算、离线 Worker 与 API、缺库降级和耗时记录 |
| E1 | 对照页、时间线、地图视图 | 进行中 | 第 15 秒地点及正反例已验证，动态分页、多时点和地图视图待办 |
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
| 2026-12-12 · B2 完成 | c0b6916 | 上传校验和、取消与迟到认领互斥、识别 Redis 拒绝 | 35 局真实录像、模拟应答丢失、过期、重复投递、显式重试和中断均通过。浏览器 14 局重试通过 | 取消仅处理尚未认领且能核对归属的任务 |
| 2026-12-12 · B1 复测 | 49fa454 | 独立集合、批次检查、原生稠密查询 | Milvus 2.6.18，真实对照通过。旧 ORM 连接失败记录为 B1/dense1.log | 见 [验收记录](V1_1.md) |
| 2026-12-12 · B3 | 75b01b3 | 逐局核对、配对建库、切换及回退 | 首轮因候选不足与部分重试统计遗漏而失败，修复后完整通过，712 条向量文档，双编码各 543 项通过 | 下一项 C1 |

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

## 本地服务状态

Docker Desktop 4.75.0 在启动时遇到 dockerInference 和 engine.sock 旧套接字。停止后将当时只含空套接字的运行目录保留到本机 Docker 目录的带时间戳备份，启动并完成隔离验收。停止 cs2v11tests 和 Docker 后复启动再次遇到 engine.sock 无法访问，目录移动被拒绝，自动审批拦截清理。当前 Docker 已停止，未重置、未删除数据卷。此问题影响后续本机 Docker 重启，不能把本轮验收当作持续在线状态。旧项目 D 盘的 API、Worker 自动重启异常，未修改。

## 2026-12-12 · C1、C2 离线报告

- 先用同一输入运行新增测试，原版没有专属结构，三份正文相同，见 `output/product_v2/C1/red.log`。新增可选 `review`，版本 `mode-review-v1`。保留原任务 API。完整复盘按失利事项列出，同一回合可同时符合首杀和下包。个人训练在解析时按队伍、Steam ID 预计算，换选手只切换本地视图。
- 战术对照按图、队名、阵营和有效首杀口径，从只读图谱统计所有合格回合。排除同系列、同内容和无可验证身份的来源。分母只用胜负已知样本。其他队另列，没有同队已知样本就不算差值。对照来源的 E 编号接在检索命中之后，C 编号按本场来源 ID 绑定。核验阶段从规范化输入和图谱重建，复用指标函数，不重新解析 Demo。通用检索正文和建议质量不在核验范围内。已保存的页面展示生成时的核验记录，不自动随图谱变化刷新。
- 用 Python 3.11 隔离环境运行 `python -X utf8 -m scripts.check_mode_reports --demo output/tagnet/ct_independent_demos/2398722__de_mirage.dem --graph output/product_v2/B3/full1/history.sqlite --output output/product_v2/C1/mirage2`，另一份为 `output/tagnet/new_demos_event_v5/Esports_World_Cup_2026_MOUZ_vs_PARIVISION_2396595_map1.dem`，输出目录改为 `output/product_v2/C1/dust`。复跑使用新目录。两份的 `summary.json` 和 `runs.sqlite` 均在本机。19、17 局分别生成 8、9 条失利事项，均有 10 名选手，对照来源分别为 76、115 局。三模式本场指标和来源一致，保存读回一致。未调用模型。
- Mirage 的 MOUZ CT 本场 6/6，对照 6/7，差 +14.3 个百分点。M80 两侧均缺同队样本，差值为空。合成例在检索零命中时仍取到历史 12/16 和未知 1 局。更改一局胜者后变为 11/16，本场事实不变，旧结果复核失败。修改来源 ID、正文、分母、队伍、选手、阵营、地图、引用或版本均标为待复核。
- `python -X utf8 -m pytest -q test_mode_reports.py --tb=short` 21 项通过。`python -m pytest -q -ra --tb=short` 和加 `-X utf8` 各 564 项及 6 个子测试通过，1 条 Starlette 弃用警告。见 `output/product_v2/C2/{verify2,default,utf8}.log`。`npm --prefix frontend run build -- --outDir ../output/product_v2/C1/web` 通过。
- 临时本地 API 读取隔离结果副本。Playwright 验证 PR 和 Spinx 分别关联 17、14 局，切到 M80 清空原选手，R1 展开 C2，MOUZ CT 展开 E58 定位 2396950 第 17 局 tick 144477。390 像素视口无横向溢出。旧任务 before 保留 19 局正文，没有新增卡片。快照见 `output/playwright/c1/`，服务已停止。本轮未重跑 Docker、云端或生产环境。

## 2026-12-12 · D1 对齐记录

- [核对命令与限制](OPENINGS.md) 和 [输入清单](opening_sources.csv)。以下路径相对 `output/product_v2/D1/`。原时钟函数固定 21 次采样，只有前 15 秒的合成例失败，见 red.log。保留默认 20 秒，产品入口独立使用 15 秒。定向测试和只从 Git 暂存区导出 app、两个新入口及两个测试的干净目录均 22 项通过，见 synthetic.log、clean1.log。
- capture1 与 align1 保留第一次失败记录。TERRORIST 与 t 字符串未对齐，pandas 导出坐标时产生末位差异。复用阵营规范化，改用可往返的 JSON 编码，从原录像重采 capture2，仍逐值核对 XYZ。align2 和最终 align3 均得到同一份逐局清单。见 `align3/manifest.json` 与 `align3/rounds.jsonl`，后者 SHA-256 为 `dde86a278549052371d2c191aeac5230aa4aba5cd6f52e45ab20f752006204f3`。227 局对齐，155 局符合装备门槛。无可用的精确开赛时间，未将全部历史库标为可比。未修改研究脚本、数据或权重。

## 2026-12-12 · D2 条件统计

- 首次运行缺少统计模块，见 `output/product_v2/D2/red.log`。新增 `ct-openings-15s-v1`。`python -X utf8 -m pytest -q test_opening_comparison.py test_product_openings.py test_opening_timing.py --tb=short` 33 项通过，见 unit2.log。合成覆盖六条件正反例、同一局多人只命中一次、重复与冲突、自匹配、未来场次、按局汇总此前最近五场、缺日期、缺样本和排除原因。
- `python -X utf8 -m scripts.check_opening_counts output/product_v2/D1/align3 output/product_v2/D2/counts.json` 通过。使用 SQLite 对地点数组独立计数，复核 6 项总量和 22 个比赛队伍组合各 3 个条件、3 类样本，共 204 组分子、分母和比赛数。Mirage 的 SnipersNest、Catwalk、Connector 各命中 30、27、16 局，分母 68。Inferno 的 Banana 至少两人、Apartments、Arch 分别命中 19、53、36 局，分母 87。不同条件可以同时命中。实测只提供当前库描述，无可靠开赛时间，不显示此前近五场或近期差值。

## 2026-12-12 · D3 只读索引

- [构建、复验和开关](OPENINGS.md)。以下文件位于 `output/product_v2/D3/`。初测缺少索引模块，见 red.log。index1、index2 的 openings.sqlite 均为 147,456 字节且 SHA-256 相同。index2/counts.json 的 204 项重算全部一致。index2/metrics.json 记录同机 22 次新进程查询 p50、p95 为 130.46、137.46 ms，220 次进程内查询为 1.21、1.28 ms。采样 RSS 从 86,769,664 到最高 87,130,112 字节。只代表 227 局开发集，未测大库吞吐。
- 运行 `scripts.check_opening_tasks`，使用 index1 和 offline1。11 份真实录像经 Worker 解析函数和本地 TestClient 检查，227 局原生观察与逐局文件完全一致，22 个组合的明细、统计和缺库降级通过。见 offline1.log 和 offline1/runs.sqlite。未连接消息队列或云模型。未切换任何默认服务。Windows 默认和 UTF-8 全量回归各 591 项、6 个子测试通过，1 条 Starlette 弃用警告，见 default.log 和 utf8.log。

## 2026-12-12 · E1 首批浏览器核对

- 使用 D3 的 offline1 任务副本、index2 索引和本机临时 API。旧页面快照 `output/playwright/e1/before.yml` 仅有通用报告和首杀对照。新增第 15 秒地点卡片，随任务切换取消过期请求。队伍来自当局输入，条件由接口返回。按命中、未命中筛选仅影响明细。任务没有观察记录时保留原页面。
- `npm --prefix frontend run build -- --outDir ../output/product_v2/E1/web` 通过。Playwright 桌面 1280 和窄屏 390 验证 Mirage 2396950 的 MOUZ 在 SnipersNest 命中 1/5，R14 和 R15 分别为正反例，切换 Vitality 后本场 4/8、同队无样本。Inferno 2394200 的 MOUZ 在 Banana 至少两人命中 2/7，R7 对应 tick 55945，切换 Apartments 得 3/7。窄屏页面宽度和内容宽度均为 390。切回旧任务 before 的 19 局正文正常。浏览器及临时服务已停止。截图与快照在 `output/playwright/e1/` 的 desktop-final.png、mobile-final.png 和各 yml 文件。
- 后端最终两种编码各 591 项和 6 个子测试通过，见 `output/product_v2/D3/{defaultfinal,utf8final}.log`。快速切换下的过期响应、其他时点、独立地图视图和旧跨场面板分页尚未验收，E1 不计入通过数。未运行付费模型或生产入库。

## 变更与候选项

当前没有偏离方案的变更。新增记录注明日期、来源、原因、影响、旧判据与新判据。候选项与执行中任务分开记录。
