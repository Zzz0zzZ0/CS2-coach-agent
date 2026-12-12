# 两图 CT 开局数据核对

## 范围与来源

仅作本地离线核对。原始 Demo 以 [31 份基线](baseline_20261212.csv) 中 Mirage 和 Inferno 的全部 11 份为准。用文件名提取比赛号，核对文件哈希、录像头地图、补丁号和总局数。研究数据来自本机 `output/stier_v1` 的 clean-v1 派生表。地图表保留原采集批次、赛事名、年份和补丁，原始远端目录不作为产品输入。未取得可随项目分发数据或录像的许可证明。只提交代码、校验清单和汇总，不分发原表、逐人记录或录像。

[文件清单](opening_sources.csv) 覆盖 clean-v1 清单的 29 项、本地顶层补充文件和 9 个未跟踪研究文件。verified 表示与旧清单逐字节哈希一致，共 10 项。missing 的 19 项只列预期哈希，包括轨迹、地点中心和部分索引。local 只表示本次记录哈希。未对本地依赖缓存或旧实验子目录作完整性背书。产品命令仅读取通过校验的 maps、rounds、round_slots、positions、events 五表，校验失败时中止。缺少其他表不推断其内容。

原研究文件保持未跟踪。以下按模块名列出用途，供定位既有结果。部分旧脚本会覆盖实验目录，复现旧实验需独立副本。产品核对无需运行或导入它们。

| 文件 | 作用和额外依赖 |
|---|---|
| scripts/audit_stier_rows.py | DuckDB 和 pandas 逐行审计，输出 row_audit |
| scripts/patches/awpy-2.0.2-bombsite.patch | 旧版解析器的包点地点修订，未应用于当前环境 |
| scripts/repair_stier_bombsites.py | pandas 从事件与回合表派生包点修订表 |
| test_stier_bombsite_repair.py | pytest 合成包点回归 |
| scripts/run_ct_stier_pilot.py | numpy、pandas 和 scikit-learn 的位置变化基准，依赖论文样本排除清单 |
| scripts/run_ct_place_change.py | 依赖上一模块的窗口，检查地点转换 |
| scripts/run_ct_scouting_pilot.py | pandas、numpy 和旧审计结果，研究两图六项条件 |
| scripts/run_ct_roster_backtest.py | 依赖旧观察模块，按阶段回测阵容 |
| scripts/train_ct_scouting_graph.py | PyTorch 训练与冻结评估，未运行训练 |

## 可复现入口

使用仓库锁文件中的 Python 3.11 环境，实际读取用 demoparser2、pandas、numpy 和 pyarrow。合成测试不依赖录像、研究脚本或研究表。新采集和对齐目录必须不存在。

```powershell
python -X utf8 -m pytest -q test_product_openings.py test_opening_timing.py
python -X utf8 -m scripts.capture_opening_checks --demos output/tagnet --output output/product_v2/D1/capture2
python -X utf8 -m scripts.audit_opening_alignment --data output/stier_v1 --captures output/product_v2/D1/capture2 --output output/product_v2/D1/align3
```

## 逐局定义与实测

- 先按比赛号和地图唯一匹配地图实例，用实际局号连接表。核对解冻和结束 tick、10 个不同 Steam ID、队伍与阵营。Team Falcons 与 falcons、PVISION 与 parivision、NaVi 与 natus-vincere 仅在当局名单和阵营一致时接受。没有跨赛事猜测改名。
- 解冻时核对 CT 五人的 current_equip_value 和装备槽位。每局五人之和除以 5 与 ct_eq 完全一致。第 15 秒独立检查，不要求第 20 秒。按每秒 64 tick 采样，从第 0 秒至第 15 秒校验引擎经过时间、回合起点、回合编号、热身和暂停计数。容许原有时钟误差 1 tick。只证明被采样的引擎时钟一致性。
- 将前 15 秒死亡事件按受害者 ID 和相对 tick 逐条比对。CT 存活要求健康值大于零、无对应死亡且位置表 alive 一致。存活 CT 的原生地点和 XYZ 坐标必须逐值相等。未引入包点变量。旧修订表标注 unresolved 的 198 行不得进入依赖包点的统计。
- 2026-12-12 核对的 Mirage 5 场 95 局、Inferno 6 场 132 局全部对齐。人均装备低于 4,000 分别排除 27、45 局，保留 68、87 局。每局保留纳入标记、原因、时点和存活 CT 地点。仅覆盖这 11 个地图实例。未对其余地图实例、其他补丁或旧实验推论作验证。年份和赛事名不足以确定比赛先后，不能据此提供近期队伍预测。

## 本地只读索引与降级

从新的逐局清单构建。构建会校验清单摘要，按地图写入切片和内容哈希，重算 204 组统计并逐一对照明细。新进程测试含 Python 启动及退出，未清理系统文件缓存。重复查询测试只测本地查询函数，内存取构建进程 RSS 采样值。下面各输出路径复跑时更换。

```powershell
python -X utf8 -m scripts.build_opening_index output/product_v2/D1/align3 output/product_v2/D3/index2
$names = (Import-Csv docs/product_v2/baseline_20261212.csv | Where-Object { $_.map -in 'de_inferno','de_mirage' }).file
$files = (Get-ChildItem output/tagnet -Recurse -Filter '*.dem' | Where-Object { $_.Name -in $names }).FullName
python -X utf8 -m scripts.check_opening_tasks output/product_v2/D1/align3 output/product_v2/D3/index2/openings.sqlite output/product_v2/D3/offline2 @files
```

本地试用时仅在隔离 API 和 Worker 环境设置 `CT_OPENINGS_ENABLED=1`。API 的 `CT_OPENINGS_DB` 指向索引绝对路径。默认开关关闭。回退时关闭开关并重新启动隔离进程即可，保留已有任务与索引。开关开启后，新上传的支持地图在清理录像前保存本场采样。旧任务不自动重算。无法采样时保留通用复盘。未配置、缺失、读不出、内容校验失败或无法排除本场时只提供本场。切片哈希用于检测变更，不证明外部数据可信，仅加载自己生成的本地索引。

- `GET /api/tasks/{task_id}/ct-openings` 返回可选 CT 队伍和地图条件。仅限成功的本地 Demo 任务，先核对已存输入哈希。
- 加 `?team=mouz` 获取本场、同队和其他队数据。明细包含比赛、地图、局号、原始 tick、存活人数、地点和命中项。加 `&condition=Banana` 只筛明细，保留统计分母。支持条件依地图而定。
- 采样点固定解冻后 15 秒。按比赛号和内容哈希排除当前比赛。无法从文件名提取比赛号时，仅在索引中有相同内容且能确定系列时使用库。时间不可核实的库使用 `undated_library`，不能解读为赛前信息或预测。
