# TAGNet 第四轮作者侧自查

2026-12-12。以 c3f90a3 为修订起点。沿用冻结实验和既有评分，未新增人工评价。以下是写作辅助记录，未开展外部同行评审。

## 可复验的检查

固定 [K-Dense 上游提交](https://github.com/K-Dense-AI/scientific-agent-skills/tree/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills)。通过 Git blob 对照，本机 scientific-writing、citation-management 入口以及 scientific-writing 的 _common.py、validate_manifest.py、check_references.py 均与该版本一致。未覆盖旧版安装收据。peer-review 的正式审稿前置声明没有依据，未运行该流程。通用 Markdown 审计器不能直接认证 LaTeX，正文绑定由项目脚本检查。

在仓库根目录、已有科学计算依赖的 Python 环境运行。最后一条是单独的作者核读检查，当前预期退出码为 1。

```powershell
$sw = Join-Path $HOME '.codex/skills/scientific-writing/scripts'
$src = 'docs/paper/source_manifest.json'
python -X utf8 "$sw/validate_manifest.py" $src --kind source
python -X utf8 "$sw/check_references.py" $src
python -X utf8 -m scripts.audit_ct_paper
python -X utf8 -m pytest -q -ra --tb=short
python -X utf8 "$sw/validate_manifest.py" $src --kind source --require-verified
```

首次引用检查报告 E205 与 E209 共用 DOI。E205 对应 TAGNet 论文，E209 是本项目的元数据审计报告。保留 E209 的原报告哈希、Crossref 链接及核查对象 DOI，将其自身 DOI 留空。重跑两项格式检查均为 66 条、零错误。严格模式只报 66 条 SOURCE_NOT_VERIFIED，全部保留。检查器不联网核实文章内容。

## 原文、主张和交叉引用

- 新增 C228、E213、E214。核对 [Deep Sets](https://arxiv.org/pdf/1703.06114) 第 1–3 页和 [Janossy Pooling](https://arxiv.org/pdf/1811.01900) 第 1–2 页。置换平均已有先例，本研究的对照同时重排玩家与边端点。移除一处重复的 TAGNet 引用，方法段保留 C206。
- 核对 [DomainBed](https://arxiv.org/pdf/2007.01434) 和 [WILDS](https://proceedings.mlr.press/v139/koh21a/koh21a.pdf) 第 1–3 页的模型选择与域偏移论述。[不完整判断](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150469)第 1 页及[累积增益](https://faculty.cc.gatech.edu/~zha/CS8803WST/dcg.pdf)第 1–2 页提供评测背景。截断、缺失值和池内归一化以本研究协议为准。软件与工作流归属补充 E204、E106 的定位。上述均为针对引用内容的核对，未声称逐篇通读出版版本。
- 检查两份稿件共 14 个文献键。每个 BibTeX 条目前的 source 标签必须出现在相应引用行的 evidence 列表中。项目脚本检查 114 条主张、52 个本地摘要和 DOI 重复，未发现剩余错误。此规则依赖本项目单行主张格式，无法判断论证是否充分。
- 主稿表 II、III、IV 分别对应补充表 S1、S2、S3 的完整输入对照。附录 A-A 对应情境权重，B-B 对应辅助预测，B-C 对应旧评分，D 对应遥测修正。B-C 的表 S7 仅展示选取的汇总，已补入[完整分条件结果](../../datasets/evaluation/ct_existing_pool_replay_report.json)路径。
- 离线重编译后逐页查看缩略图，放大主稿第 1、8 页和补充第 3 页。字体均嵌入，无越界或未定义引用。594 项测试及 6 个子测试通过，1 条 Starlette 弃用提示。日志保存在本机 output/tagnet/audit_dec12 下的 kdense4、draft4 和 pytest4.log。

## 港硕申请用研究简介草稿

This study asks whether graph-based representations of defensive openings transfer across Counter-Strike 2 maps. It compares graph and nongraph encoders on matched inputs and evaluates frozen models on 246 windows from 12 additional series across six maps. The graph-to-nongraph recurrent loss ratio was 1.016 (model-based 95% interval 0.996–1.036), leaving a graph advantage unresolved. Equipment accounted for the largest share of cluster separation in all 18 development fits that combined the recurrent graph model with context. This finding highlights how stable groups can reflect team resources even when the research question concerns tactical behavior.

主结果见主稿表 IV 和 [冻结审计](AUDIT_FROZEN_20261212.md)。这段简介描述研究结果，不代替个人贡献说明。使用 working manuscript 状态，不宣称录用、发表、等效性或教练效果。

## 第四轮待办与第五轮更正

先查[作者核读入口](AUTHOR_REVIEW.md)。提交 `f017aa3` 已记录唯一人类作者、单位、AI 辅助及旧评分论文使用同意。以下清单仅对尚未确认的部分适用。第五轮已写入相关声明草稿，未将同意范围扩大至原始材料公开。

1. 按实际情况区分本人、合作者和上游作者在研究设计、数据处理、代码、实验和写作中的贡献，提供对应提交或记录。补姓名、顺序和署名同意。
2. 逐项确认录像、上游代码与权重、衍生结果、旧评分及图表的许可范围。区分申请材料展示、匿名审稿、公开再分发。旧评分需核对收集时同意范围，无法确认时先隔离对应材料并评估对正文的影响。
3. 记录实际 AI 辅助、资助、利益冲突和数据获取条件。确认后再处理 REPRO 与 DECL。现有问题无需补题。只有研究问题扩展到战术相关性时，才考虑三人各六题的探索性评估。
