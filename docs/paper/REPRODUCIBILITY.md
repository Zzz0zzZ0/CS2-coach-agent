# CT研究复现说明

2026-12-12 更新：[第二轮审计第 5 节](AUDIT_FROZEN_20261212.md) 给出独立目录的冻结前向复验入口。需要本地冻结特征、权重、原 Git 对象和 CUDA。本地 108 份新前向通过核对。以下数值包本身仍只支持缓存重算。

区分数值重算、冻结前向、重新训练与原始观测重建。目前可独立运行的是主要技术结果的本地数值重算包；完整训练、原始Demo和人工材料尚未构成可公开下载的数据包。

## 已运行通过的数值重算

本地包为`output/tagnet/ct_confirmation_numerical_replay.zip`，约1.3MB，含124个校验条目和一个清单。内容包括108份冻结逐窗口损失/分量/表示数组、六图样本索引、原协议、主要结果、独立CPU脚本及依赖记录。不含模型权重、训练输入、Demo、人工回传、银标或凭据。

在解压目录执行：

```powershell
python -m pip install -r docs/paper/replay-requirements.txt
python scripts/replay_ct_confirmation.py --root . --output replay.json
```

已在独立解压目录以隔离Python模式实际运行，清单哈希通过。重算108份预测文件、216个系列×条件×种子记录，核对12系列的六条件均值、主要比值和两种区间，绝对容差1e-10。见[解压重算收据](../../datasets/evaluation/ct_confirmation_extracted_replay_report.json)与[构建及包SHA收据](../../datasets/evaluation/ct_confirmation_numerical_replay_report.json)。

此步骤从缓存损失开始，不重新计算解码器损失，不验证新模型推理、重训或战术相关性。独立统计实现另有与冻结评估器一致性的单测。

## 冻结前向与统计汇总

需要源特征`output/tagnet/ct_deployment_inputs_p1_v03`、源划分`output/tagnet/ct_grouped_confirmation_v7/folds.json`、108份源G4权重及源库`output/tagnet/ct_reconstruction_matrix/G4__*`、新队列输入核查`output/tagnet/ct_independent_inputs`。权重与输入哈希由`ct_independent_confirmation.json`及`ct_independent_analysis.json`指定。

在还原所需材料的新工作副本中执行；对应输出目录必须不存在，不删除当前冻结结果来腾空目录：

```powershell
& output/tagnet/.venv-gpu/Scripts/python.exe -X utf8 scripts/evaluate_ct_independent_confirmation.py
& E:/Anaconda/python.exe -X utf8 scripts/evaluate_ct_independent_confirmation.py --summarize
```

GPU环境负责冻结前向，参考CPU环境提供SciPy。实际版本见[环境收据](../../datasets/evaluation/ct_paper_environment.json)。上述解释器路径属于本机记录，其他机器需替换。跨硬件、驱动及数值库的新推理不承诺逐位一致；缓存损失的重算才使用1e-10比较。

## 从头训练与源拟合模式

完整开发入口`run_ct_reconstruction.py`接收`--protocol`、`--input-dir`、`--run-dir`、`--output-dir`。恢复源特征、划分后，以下为原布局的入口示例，不是本轮新增训练：

```powershell
python scripts/run_ct_reconstruction.py --protocol datasets/selections/ct_reconstruction_matrix.json --input-dir output/tagnet/ct_deployment_inputs_p1_v03 --run-dir output/tagnet/ct_grouped_confirmation_v7 --output-dir output/tagnet/ct_reconstruction_matrix
```

重训权重另存并记录新哈希，不能冒用原冻结权重身份。源模式、情境模式及迁移分别见`analyze_ct_deployment_patterns.py`、`analyze_ct_context_patterns.py`与`transfer_ct_independent_*`，参数和哈希以对应协议为准。

目前没有公开的下载后全链路训练验收。没有源特征或原权重时，应明确该层不可运行，不能用数值重算成功代替。

## 原始输入、情境版本和人工材料

原始采集采用冻结清单及预列替补；预算不构成任意补样许可。冻结输入解析用demoparser2 0.41.3，0.42.1仅作隔离诊断。情境v1支持166窗口，v2支持226，当前保守v3支持245且一窗口四个HE时刻未知；后续修正须保留旧输入与结果，重放原策略，不能在新查询上重拟合或挑权重。当前版本见[兼容说明](../CT_UTILITY_COMPATIBILITY.md)及唯一总计划。

`audit_ct_existing_judgments.py`和`evaluate_ct_existing_pool.py`需要原回传与精确刺激核对材料。原始回传未打包；人工和银标保持区分。公开受限候选池汇总不能实现逐评审审计。

## 公开、许可与匿名状态

软件许可证为MIT，这不自动赋予游戏录像、第三方资产或人工材料的再分发权。本地数值包尚待作者的权利与匿名核读，没有上传数据归档或匿名平台。

[期刊现行说明](https://transactions.games/submit/submission-guidelines)的2025年起双匿名通知优先于页面旧的单盲段落。当前工作库、许可证、来源URL和元数据没有完成匿名处理。作者需确认公开范围、原始材料访问条件及审稿去标识方式；当前包不称为可直接提交的匿名研究包。

## 工作稿PDF构建

第五轮使用下方命令，将目录名 draft3 换为 draft5。[署名版收据](../../datasets/evaluation/ct_manuscript_build_20261212_r5.json)记录本机哈希。核看全部页面缩略图及主稿首页、补充第 1、3、4 页局部。字体全部嵌入，无越界或未定义引用。主稿 3 条 Underfull，补充 0 条。

### 第五轮逐系列统计复算

从仓库根目录执行，使用项目科学计算环境。参考 K-Dense statistical-analysis 的估计目标、抽样单位和假设检查流程。区间由项目脚本计算，没有运行该技能的示例软件栈。

```powershell
python -X utf8 -m scripts.audit_ct_series
python -X utf8 -m scripts.audit_ct_paper
python -X utf8 -m pytest -q -ra --tb=short
```

对照采集清单、候补队名、主结果和图源表。逐系列取两个损失的对数差。每图两场的差值平方除以四即该图均值的估计方差。六图方差之和除以 36 得总均值的估计方差。各图方差份额平方和的倒数给出 Welch–Satterthwaite 自由度，每图残差自由度均为 1。两套比值区间与冻结记录在 1e-10 内一致。Python 3.11 项目环境生成[结果文件](../../datasets/evaluation/ct_series_audit_20261212.json)，另用 Python 3.13.9 和 SciPy 1.16.3 复算。

逐图排除改为剩余五图等权。逐重复队名排除仍要求六图齐全，缺图输出 null。名称来自预列清单，按实际采集的系列 ID 连接，包含 Mirage 替补。没有按队员身份合并。两项均为事后敏感性分析，不能消除队伍或赛事相关性。日志见本机 output/tagnet/audit_dec12 下的 draft5 和 pytest5.log。

### 第四轮构建存档

第四轮使用下方命令，将目录名 draft3 换为 draft4。以[第四轮收据](../../datasets/evaluation/ct_manuscript_build_20261212_r4.json)为准。正文 9 页，补充 4 页，正文 3 条 Underfull，补充 0 条。引用和证据检查见 [K-Dense 核对记录](KDENSE_REVIEW_20261212.md)。

2026-12-12 修订版使用本机既有便携缓存。默认缓存发生跨盘索引重命名错误，改用同盘缓存后离线编译成功。在仓库根目录运行，复验时将 draft3 改为未用目录名。

```powershell
$env:TECTONIC_CACHE_DIR = (Resolve-Path output/tagnet/ct_paper_tools/cache).Path
$exe = (Resolve-Path output/tagnet/ct_paper_tools/tectonic.exe).Path
$out = (New-Item -ItemType Directory output/tagnet/audit_dec12/draft3 -ErrorAction Stop).FullName
Push-Location docs/paper/manuscript
try {
    foreach ($name in 'main','supplement') {
        & $exe --only-cached --keep-logs --outdir $out "$name.tex"
        if ($LASTEXITCODE) { throw "$name failed" }
        pdftoppm -scale-to 330 -png "$out/$name.pdf" "$out/$name"
    }
} finally { Pop-Location }
```

[12 月构建收据](../../datasets/evaluation/ct_manuscript_build_20261212.json)记录本机源文件、图与 PDF 的字节哈希。换行转换或编译时间可能影响哈希。主稿 main.pdf 共 9 页，补充 supplement.pdf 共 4 页。逐页查看缩略图，放大主稿第 2、6、8 页修订内容。PyMuPDF 核对全部字体嵌入，日志无 Overfull、未定义引用或缺字。主稿 4 条、补充 1 条 Underfull 提示。PDF 与缓存仅保存在本机。

### 10 月构建存档

本轮使用本地便携Tectonic0.17.0编译原IEEEtran源，未上传文稿到在线编译服务。在`docs/paper/manuscript`目录分别编译`main.tex`和`supplement.tex`，两者均读取同目录的`preamble.tex`、文献库和图表。建议两个输出目录分别保存辅助文件：

```powershell
tectonic --keep-logs --outdir <主稿构建目录> main.tex
tectonic --keep-logs --outdir <补充构建目录> supplement.tex
```

主稿9页（含参考文献），独立补充4页；字体映射修正为Times兼容正常/粗体/斜体/粗斜体，不改IEEE标准字号、页边距和双栏尺寸。Tectonic编译通过；桌面内置编译器亦核查两份源。pdfLaTeX分支保留IEEEtran的Times配置，未在本机单独运行pdfLaTeX。

软件来源、源文件和PDF的SHA及页面核查范围见`ct_manuscript_build_report.json`。本机PDF为`output/pdf/ct_cross_map_draft.pdf`和`output/pdf/ct_cross_map_supplement.pdf`，均为工作稿；数值包只复现聚合，不承担整份PDF构建。官方参考骨架在`templates/ieee/`，未经改动且保留原许可。
