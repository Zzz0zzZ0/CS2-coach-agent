# 40 秒异步信念网络 · T4 预检与待执行协议

2026-12-14，exploration/topo-utility。**正式训练 0/72，T4 未分配，无待释放运行时。** 本机 Chrome 已启动、扩展启用，但浏览器通信组件缺失。Google Colab CLI 还需要账号授权。未上传任何文件。无法判断 M3 是否稳定领先、能否超过 tok_plus，暂不扩展 55 秒或增加 NAV。下表只记录已有 CPU 基线，不能把单折先导当作矩阵结果。

## 已验证

- [GitHub Actions 7bd7912](https://github.com/Zzz0zzZ0/CS2-coach-agent/actions/runs/49226059427) 成功。Node 24.22.3，未见 Node 20 提示，620 通过、30 跳过。按先导报告复跑本地两套测试分别 20 通过和 5 通过、1 跳过，加入收据与脱敏测试后含 Torch 共 22 通过。
- [打包程序](../../scripts/async_ct/t4_bundle.py)生成的执行代码在 CPU 上用 Mirage 源训 12 窗、源验 8 窗试跑两轮，覆盖六条路径，仅检查运行和数值。没有使用本机 GPU。正式数据 56,517 窗，2025 开发 30,060 窗，静默 12,105 窗。仅限 2023–2025 隔离产物。
- 数据 ZIP 为 60,850,488 字节，本次 SHA-256 为 `0ee75c021b4de322ebfacecbde2c730b3c552619cceb09ddf44f2df71e53ebd5`。只含 tokens.npy（8–10 列清零）、offsets.npy、folds.json（数组顺序同本地 MAPS，只有三组匿名行号）、privileged.npz（counts、belief、cluster、enemy_distance、risk）。本地回读逐列比对，检查赛事与系列隔离；云端运行前再检查包哈希和白名单。禁止上传 meta、oracle、原始坐标、地图库、原表、确认年与整个项目目录。

|模型|每个实例可训练参数|每配置独立训练实例|
|---|---:|---:|
|M1|218,310|2|
|M2|331,170|2|
|M3|336,835|1|
|M3-nodist|331,650|1|

## 2025 既有基线，六图 / 去 Nuke 五图

|子集|输入|CE|ECE|风险 AUROC|
|---|---|---:|---:|---:|
|全体|cat_local|.67975 / .68000|.09171 / .09186|.64218 / .64818|
|全体|tok_only|.63979 / .63740|.07975 / .08546|.64519 / .65059|
|全体|tok_plus|.64911 / .64768|.08772 / .09244|.65074 / .65778|
|静默|cat_local|.56331 / .55535|.08311 / .08245|.60642 / .61613|
|静默|tok_only|.55375 / .54832|.08179 / .08696|.60249 / .60697|
|静默|tok_plus|.56030 / .55571|.08574 / .09077|.61455 / .62172|

来源为本机 causal_v1/cat_tokens/metrics.csv。tok_plus 添加了含 NAV 的整组特征，其相对 tok_only 的差异不能单独归因于 NAV。

## 待执行

1. CPU 环境运行 `python -m scripts.async_ct.t4_bundle`。本机目录 output/tagnet/topo_utility/dev/causal_v1/t4_40_v1/。Chrome 打开 Colab 用 belief40.ipynb，数据文件仅 data.zip。先运行前两格确认 T4、哈希和 f4（Mirage）M3 种子 42 的耗时、吞吐与显存。若异常停下释放。正常后第三格复用试跑，完成其余 71 项，下载 results.zip 后第四格释放。也可由已授权 CLI 分别执行 pilot.py 和 matrix.py。
2. 6 折 × 3 种子（0/1/42）× 4 模型，共 108 次独立拟合。宽 96，3 层，4 头，dropout .1，20 轮，批 256，AdamW，峰值 .0015，权重衰减 .0001。首轮按步线性预热，随后按步余弦退火。保留原主选模规则，独立信念用源验 CE，独立风险用源验 BCE，联合用源验 joint_loss。两个分量最优轮次只作诊断。开发行仅用于选模结束后的预测。
3. 本机 CPU 执行 `python -m scripts.async_ct.t4_review results.zip 云端打印的SHA256`。回传仅含匿名预测、权重、收据。核验每折索引、配置、主选轮及每个头前 16 行复放（最大概率误差 <1e-4）。本地用 rid 对齐，按 ladder_stats.evaluate、系列逆窗、赛事 10,000 次配对重采样、种子 61473 报全体和静默。metrics.csv 存逐种子、指标均值与范围、概率集成及逐图结果，paired.csv 存 M3 对 M2、nodist、tok_only、cat_local、tok_plus 以及 M2 对 M1 的区间。暂无回传，相关代码尚未经真实 T4 端到端验收。
4. M3 与 M2 同时改变联合训练与风险输入。M3 与 nodist 同时改变距离监督和距离摘要输入。M2 与 M1 同时改变交互方式与容量。三组差异均需按模型整体解释，不能单独认定某个组件的纯因果贡献。
