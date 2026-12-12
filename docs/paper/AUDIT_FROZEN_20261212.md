# 第二轮论文审计 · 从发布权重到检索证据

2026-12-12，接续[第一轮](AUDIT_20261212.md)。论文工作稿与冻结实验保持原样。本次核查支持把论文写成一项六图受控迁移研究。原有结果没有证明图编码优于匹配对照，也不能从聚类稳定性推出检索有用。按当前研究问题，无需新增人工题。

## 1. TAGNet 的实际学习路径

核对[上游固定提交](https://github.com/weyoung-open-lab/TAGNet-CS2/tree/1a7ac7cf817ba5ba476e94b3bee36046f4fef56c)，本地作者稿 SHA-256 与 E205 完全一致。以下页码指作者稿。尚未独立取得并逐页比对 IEEE 出版版本。

| 论文主张 | 证据 | 判断 |
|---|---|---|
| C223，原研究的空间表示和扩展方向 | 第 2 页公式 2、第 3–4 页表 II、图 2，第 11 页局限与后续方向 | 支持平面距离、20 维地点编码、跨图迁移及联合训练扩展。垂直结构首先被列为困难，建议将第 18 行的三个“明确未来方向”拆开叙述 |
| C206，重建与聚合 | 第 4–5 页，[训练实现](https://github.com/weyoung-open-lab/TAGNet-CS2/blob/1a7ac7cf817ba5ba476e94b3bee36046f4fef56c/scripts/train_tagnet.py#L507-L606) | 三个头直接读取逐帧图表示。原作者明确说明聚合器固定，不应表述为本研究发现了训练错误 |
| C206，聚类范围 | 第 4 页图 2，第 5–6 页，[聚类实现](https://github.com/weyoung-open-lab/TAGNet-CS2/blob/1a7ac7cf817ba5ba476e94b3bee36046f4fef56c/scripts/analyze_results.py#L274-L337) | 读取整张嵌入表进行聚类。不要误写为用 697 局训练编码器 |
| C183，本稿的可检验差异 | [本项目模型](../../scripts/run_ct_reconstruction.py#L34-L100) | 由最终表示解码整窗。改变了观测与目标，不能直接比较两篇论文的绝对损失 |

重设发布种子 42 后，在载入权重前按参数名对照发布检查点。情境投影 4/4、时序编码器 4/4 张量逐值相同，快照编码器 0/45 相同。另取训练集前两个样本反传，分别有 0、0、45 个参数张量获得非空梯度。这两项分别检查最终状态和损失路径，不能还原训练中的每一步。

对齐 697 × 64 个发布向量。CPU 重放最大绝对误差 0.000594854，未过 0.00001。RTX 4060 Laptop，PyTorch 2.14.1+cu130，普通矩阵乘法 IEEE、cuDNN RNN TF32，最大误差 0.000006795，通过同一阈值。两个环境版本也不同，单凭本轮对比不能隔离原因。[既有同环境精度诊断](../TAGNET_NUMERICAL_DIAGNOSIS.md)另有控制试验。

## 2. 冻结拆分和新前向

冻结版本 `6b882a4095770b0e0730c1c808ee139e5c9cd599`。现有产品版解析器与时钟服务均不匹配冻结摘要，历史 Git 对象逐字节匹配。仅在新目录导出旧版评估程序和所需输入，原目录未回退。12 份本地 Demo 哈希均与采集清单、特征收据一致。开发和确认之间按系列 ID、原始内容哈希均无交集。每个 G4 折内训练、验证、开发测试三者系列互斥，目标地图在训练和验证均未出现。

| 目标图 | 训练窗口 | 验证 | 开发测试 | 新确认 |
|---|---:|---:|---:|---:|
| Ancient | 218 | 40 | 84 | 44 |
| Anubis | 293 | 40 | 41 | 42 |
| Dust2 | 231 | 42 | 85 | 46 |
| Inferno | 154 | 43 | 118 | 35 |
| Mirage | 207 | 40 | 75 | 41 |
| Nuke | 260 | 40 | 62 | 38 |

各折复用开发系列，不把训练数跨折相加。Mirage 原定 2398721 的分段问题及改用 2398722 的原因来自采集记录。独立确认候补已预列、赛事和地图匹配。文件记录支持替换顺序，不能独立证明研究者此前未看过任何输出。保留非纯时间外推的限定。

- 逐项核对 108 份权重和 108 份训练候选库的冻结哈希、训练与开发测试索引。训练日志选中的轮次均为第一次达到最低验证损失的轮次。[选择代码](../../scripts/run_ct_reconstruction.py#L314-L341)按验证系列等权取均值。未重训或重新求出每轮验证损失。
- 从冻结特征重新前向。108 份预测的逐窗损失、七分量和嵌入全部与原数组逐值相同。216 行系列、条件、种子汇总及 12 行系列汇总与归档一致。几何平均比值 1.01576348736。统计环境下区间端点有末位差异，所核对主区间与异方差对数区间的最大绝对差小于 1e-12，沿用原 1e-10 容差。
- [聚类](../../scripts/analyze_ct_deployment_patterns.py#L25-L50)以源训练表示拟合并用源轮廓系数选 K。[检索](../../scripts/retrieve_ct_independent_context.py#L77-L105)用训练索引计算统计量和直接匹配尺度，[情境归一化](../../app/services/ct_context_retrieval_service.py#L47-L75)从源数据取尺度。已核对存档的候选集合和输出，未从头重拟合所有聚类。

## 3. 哪些结论值得写进申请稿

**装备与簇间距离。** 用质心方差与两两平方距离成比例的恒等式，独立重算 G4 的 18 组 Graph + GRU 加情境拟合。状态、装备、比分和道具的平均份额依次为 2.66%、66.55%、6.34%、24.45%。装备在 18/18 组中份额最大。这是给定坐标和尺度下的事后分解。状态输入已含装备，不能把份额解释为因果重要性或移除装备后的效果。

**共同接受的选择效应。** 新系列产生 246 × 3 = 738 次查询与种子组合。模型与纯情境方法共同接受 639 次，仅模型接受 35 次，仅纯情境接受 33 次，双方均拒绝 31 次。模型共接受 674/738，其中情境已知分母为 735。共同接受子集的 18 次比较平均 ARI 为 1.000，跨种子平均为 0.96273。两者仍有 68 次接受决定不同，738 次也不是独立比赛。建议修订 C192 时加入以下两句，并新增审计证据绑定。

> The two procedures accepted different subsets in 68 of 738 query–seed assignments. Among the 639 assignments accepted by both, the mean adjusted Rand index across 18 map–seed comparisons was 1.000.

**检索与旧评分。** 按五个快照核对三版道具完整窗口数 166、226、245。最后一版 Inferno 第 20 局在 12、15、18、20 秒仍有未知值。126 个检索文件均核对了哈希与候选索引。重算七项首位变化与补充材料 C193–199 一致。改变第一名不代表相关性提高。912 行旧逐查询记录汇总为 228 个单元，C160–167 的 32 个表值在稿件精度下一致。完整组为 3 个查询、17 对；全部数字组为 5 个查询，有用性 30 对、相似性 29 对。重新运行旧刺激核对，43 个旧配对通过身份检查，评分文件摘要及审计报告与归档一致。完整组有 19 对数值记录，排除源训练集之外 2 对。按原实现重算折扣增益和宏平均，数值最大绝对差 2.23e-16 以内，其余字段一致。单查询计算沿用原实现，宏平均另由独立脚本核对。不合并银标，不补题。

## 4. 文献核读与原创性边界

建议优先补入 [ggViz](https://arxiv.org/abs/2107.06495)。作者已用 CS:GO 跟踪数据按草图检索相似局面并开展专家评估。当前工作的区别在于从实测开局窗口查询、目标地图排除、源侧拟合与情境对照。不能将“首个相似局面检索系统”作为创新点，亦不能借用该文专家评价证明本系统有效。

本轮对 13 条已有文献做分层核查，不代表全部全文核读完成。

- TAGNet 的作者稿与实现见第 1 节。[X-Ego](https://arxiv.org/pdf/2510.19150) 第 4–5 页支持 Mirage 和按回合划分，[动作估值](https://arxiv.org/pdf/2011.01324) 第 4 页支持有向导航图。[移动生成](https://arxiv.org/abs/2408.13934)摘要支持任务差异，具体训练地图和场景仍需对全文核读。
- [Deep Sets](https://arxiv.org/abs/1703.06114)、[Janossy Pooling](https://arxiv.org/abs/1811.01900)、[DomainBed](https://arxiv.org/abs/2007.01434)、[WILDS](https://proceedings.mlr.press/v139/koh21a.html)、[聚类稳定性综述](https://arxiv.org/abs/1007.1075)核对标题、摘要与引用目的。集合不变性和置换平均已有先例。综述中的理想化与实际优化区别仍需精确页码。
- [不完整判断](https://www.nist.gov/publications/retrieval-evaluation-incomplete-information)和[累积增益](https://faculty.cc.gatech.edu/~zha/CS8803WST/dcg.pdf)支持评测背景。指数增益、截断与缺失值方案由本稿协议定义。[scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html)与[Scientific Agent Skills](https://arxiv.org/abs/2609.00065)只作软件及工作流归属。

下次优先核查逐文献页码，补 ggViz 对照，再同步稿件、主张哈希与证据表。作者身份、贡献、同意与使用授权、AI 辅助声明仍需本人确认。当前不是投稿定稿。

## 5. 复验入口

以下路径相对仓库根目录。使用原本地输入，使用新输出目录，已有收据不覆盖。冻结权重与本地评分材料不随代码提交。本次 GPU 环境为本机既有 PyTorch 2.14.1+cu130，统计环境为 Python 3.11，安装了 NumPy、SciPy 和 scikit-learn。PowerShell 中 `$gpu`、`$py` 分别指向这两个解释器的绝对路径。

```powershell
$out = 'output/tagnet/audit_dec12'
& $py -X utf8 scripts/verify_tagnet_reference.py --upstream-dir output/tagnet/upstream --output-file "$out/reference.json"
& $gpu -X utf8 scripts/verify_tagnet_reference.py --upstream-dir output/tagnet/upstream --output-file "$out/gpu.json" --cuda-replay
& $gpu -X utf8 -m scripts.audit_ct_frozen --check-demos --stats-python $py --replay-dir "$out/final"
& $py -X utf8 -m scripts.audit_ct_secondary
& $py -X utf8 -m scripts.audit_ct_existing_judgments --output-dir "$out/old_audit"
& $py -X utf8 -m scripts.evaluate_ct_existing_pool --protocol datasets/selections/ct_existing_pool_replay.json --output-dir "$out/pool"
& $py -X utf8 -m pytest -q -ra --tb=short
```

CPU 校验按原阈值返回失败，GPU 单独执行。首次新前向在统计阶段因 GPU 环境缺 SciPy 停止，保留 run1，改为双解释器。run2 和 final 均完成，最终核对 108 份输出。只查训练拆分、权重和库时可省略 `--replay-dir`，无须 GPU。输出日志位于本机 `output/tagnet/audit_dec12/` 的 final.log、tables.log、old_audit.log、pool.log、pytest_final.log。全量测试 593 项与 6 个子测试通过，一条 Starlette 弃用警告。
