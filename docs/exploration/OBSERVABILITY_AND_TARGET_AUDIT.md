# 对手可观测性与预测目标审计 · 2026-12-14

**Go：先做公开战损历史的简单基线，主目标选未来 15 秒 T 击杀 CT。No-Go：暂停异步架构、扩大原始分卷和把雷达点亮当作真实视野。** 现有 tar 比己方轨迹多出可用的受损信号，也有若干暴露代理。仅凭这些表无法还原 CT 实际看到、听到的敌方位置，尚无证据表明可以显著缩小信息差。先测增量再决定工程投入。本轮未训练。

[原时间相对于 15 秒分桶](UTILITY_TIMING.md)仅 −.00065 至 +.00388 AUROC。[全知与 CT 的差](DYNAMIC_FEASIBILITY.md)约 .14–.17，来自旧目标与特定基线。两者量级支持优先查信息来源，但后者不能直接当新目标的分母。

## 1　哪些信息能进入部署输入

假设模拟同队共享各自 HUD 和公开消息。只取已经到达的事件，记录 tick 仅是服务器时间。没有客户端延迟记录，第一版建议统一迟看 1 秒并做延迟敏感性检查。没有证明共享或接收的字段默认关闭。

|信号|证据与判决|
|---|---|
|队员损血、掉甲、阵亡|**可用**。CT 自身 ticks 的 health、armor 变化及所在位置可得。Mirage 有 263 次同局 CT 血量下降，20 秒内有下降的回合 14/21。damages 有 252 条 T→CT 记录，两种计数口径不同。只编码己方受损时刻、幅度与己方位置，保留摔伤、友伤等混合来源，不用上帝视角筛成纯敌伤。|
|公开击杀与人数|**可用最小集**。从已发生的 kills 或开发快照 kill 加回合槽位还原双方死亡计数、距上次减员时间。己方死亡地点仅取己方已知位置。40/55 秒风险集中已有 T 阵亡的局数 27,356/27,852，已有 CT 阵亡 25,221/25,683。不得由击杀者坐标反推出隐藏位置。|
|CT 打中 T、闪光|**不直接可用**。damages 可见攻击者与受害者，不代表 CT 知道命中或对手剩余 HP。没有独立 flashes、player_blind 或逐人致盲时长。kills 的 assistedflash、attackerblind 仅在发生击杀后描述部分情形。|
|雷达与视线|**仅代理**。ticks.spotted 是单布尔值，没有观察者掩码。Mirage 的 T 行中 35,463 条为真，其中 31,029 条已死，仅 4,434 条存活，20 秒内有存活点亮的回合 5/21。不能据此解锁敌方精确 XYZ。己方 yaw、pitch 可算视锥，缺历史遮挡、烟内可见度和客户端视野，NAV 无法替代射线可见性。|
|脚步、枪声、包声|**仅代理**。footsteps 有 radius、duration、step，Mirage 的 T 记录中 7,060 条 step 真、2,105 条假。shots 有 weapon、silenced，含投掷动作，无单列 weapon_fire 表。距离筛选未证明听到，更不能输出音源精确坐标。bomb 记录完成下包等事件，不能恢复听见开始下包、假拆或中断。只用已公开下包时间退出风险集。|
|烟、火、弹道|**仅离线候选**。smokes、infernos 有起止和坐标，grenades 有实体轨迹。即便已经起效，也不能默认全图知道位置、归属和投掷者。无感知证据时禁用敌方事件，禁止提前读取终点或 end_tick。|

**清洗层。** output/stier_v1 混年文件只查 schema，不读记录、字典或统计分布。数值只取已隔离的 2023–2025 快照。events 还列出 weapon、hs、as_slot、flash_assist、thrusmoke、penetrated、a_place/v_place、ax/ay/vx/vy。武器、爆头、助攻等要先核对对应版本击杀栏，位置及穿透细节不自动公开。positions 有 place、active_weapon，无血量、点亮和朝向。round_slots 的 armor 等为回合属性，不能还原损血。utility 有投掷、起效、结束和坐标，round_bomb 有下包 tick 和地点。现有隔离投影只证实 kill/end、plant 与道具，不能从 schema 断言混年 events.type 没有别的枚举。未读取修复表。

**回退成本。** 两图当前导出缺少明确爆炸事件、逐人受闪、观察者掩码、客户端消息和听觉接收记录。若确需补证，先在已有、获准且与冻结集不重叠的一个开发 .dem 上 CPU 流式解析一局，检查对应属性、爆炸和开始/取消事件能否提取，再扩到一图，保存聚合对账。找不到合规样本就停。不同比赛只能验证方法。即使重解析也不保证有真实客户端感知，最终可能需要同步 POV。未动历史 Demo。

## 2　两个异常的证据边界

**HE：禁用 t_start 作爆炸时钟。** 246,803 条中 218,126 条为 423 tick（6.609375 秒），23,668 条为 424，3,314 条为 110。45 个赛事的中位数分别落在这三档的有 37、7、1 个。E01 为 110，E02–E05 均为 424。所有 HE 的 t_start=t_end，423/424 档还有 3,897 条越过回合结束。

前缀两图都属 E01。Mirage 48、Inferno 69 条均按投掷者、起止 tick、首尾 XY 唯一匹配同一 CBaseCSGrenadeProjectile 连续轨迹，跨度全为 110 tick。116 条在 shots 后 7 tick 开始，1 条晚 4 tick。按图内无歧义投掷者名、分段回合与轨迹时间匹配到的 25+31 个 HE 伤害时刻均早于末帧 **5 tick**。damages.attacker_steamid 为 double，不能拿浮点转字符串精确联接。

这证明缓存中清洗开始时间对应轨迹末帧，和造成伤害时间有偏差。局部无需用单位错误或跨弹错配解释。**423 档真实根因仍未证实**。最可疑的是不同赛事的实体保留时间或上游取末帧逻辑变化。缓存里没有该档原始样本，不能排除分组拼接或字段变更。最小补证是同一 423 档地图的一段 grenades、shots、damages 与清洗记录，检查实体连续性、复用、最后移动、伤害和末帧差。未下载。暂只用己方投掷历史，不统一平移时间。

**包点：旧列塌缩到 B。** 三表时钟一致且另两表地点一致的 34,642 局，旧列仅 78 次 A。17,819 次冲突中 17,812 次是另两表 A 被记成 B，反向仅 7 次。原始 rounds 和 bomb 按局与 tick 对齐后，两图 15 次全被 rounds 记为 B，其中 bomb 有 8 次 A。错误在清洗前已存在。[Awpy #416](https://github.com/pnxenopoulos/awpy/issues/416) 记录地图间地点编号不通用，与旧解析器固定编号判断失败相符。没有当时解析构建和完整代码链，不能断定每条根因。禁用旧列、不翻转、不把同源表互证当独立真值。

## 3　候选目标与覆盖

六图 64,362 局，冻结结束后 t 秒仍在局内、双方各五槽且各有存活、活人坐标有限、任一下包时钟尚未触发。40/55 秒各有 56,637/46,887 个窗口，同局可重复。以下为未加权计数，覆盖分母为各自风险集。

|目标|40 秒|55 秒|
|---|---|---|
|**主目标** (t,t+15] 至少一次 T 击杀 CT|56,517（99.79%），正 18,815，负 37,702，正率 33.3%|46,776（99.76%），正 17,232，负 29,544，正率 36.8%|
|首次该类减员的受害区域 A / B / 其他 / 无|56,502（99.76%），8,150 / 5,677 / 4,973 / 37,702|46,773（99.76%），7,843 / 5,145 / 4,241 / 29,544|
|离线 T 槽位 A / B / 其他 / 死亡|56,574（99.89%），61,493 / 27,439 / 143,191 / 50,747|46,814（99.84%），51,081 / 26,539 / 99,835 / 56,615|

- 主目标排除友伤、自杀、回合结束后击杀。下包若在预测窗内发生仍计其后局内击杀。提前结束 4,382/4,980 局，按实际结束截断，不要求未来存续。无法解析受害者或 CT 死亡的攻击方、当前死亡时钟冲突均标未知。对有完整期末 CT 快照且未提前结束的 52,144/41,795 窗逐槽校验累计死亡，另标未知 1/3 窗。双证据一致子集 52,143/41,792，正例 16,502/14,752。该子集有未来存续偏差，只作质检。期末快照不能独立证明攻击方身份。2025 主目标正例为 9,688/30,060 和 9,104/25,023。
- 区域取受害者 XY 到最近静态 A/B 锚点 ≤1000 单位，否则其他。首次同 tick 多死或坐标不全另标未知 15/3 窗。二维跨楼层混淆，尤其 Nuke，不能称为防区失守或把其他称为中路。
- 信念监督用当时存活 T 的 XYZ 和同一距离阈值，等距取 A，死亡另列。按五人计数比例算交叉熵，另报存活条件下的区域校准，防止公开死亡数主导得分。只作监督，阈值与历史补丁适配尚未验证。

## 4　待审阅的最小验证

1. 先锁 40 秒，55 秒作一致性检查。固定同一批窗口、六图留图、排除目标图整系列、源期按赛事切验证，2025 只作开发。CPU 固定正则逻辑回归，不扫超参。A 为 CT 站位历史、人数与己方投掷，B 加公开双方死亡次序、最近时间及人数轨迹，C 在 A 上加全知 T 状态与距离。旧 Y15 只作桥接，不能将不同队列的分数直接相减。
2. 以同目标 C−A 重估差距。建议主门槛为 C>A，B−A 至少 .01 且覆盖差距 ≥10%，按系列逆窗数加权、六图等权、赛事整群配对重采样 10,000 次的 95% 区间下界大于零，55 秒同向。另报 log loss、校准和无先前击杀分层。门槛是本次提案，未执行。
3. 若未通过，停在简单基线。单图 HP 只够核实字段，不能支持跨图增益结论。若通过，先把己方损血做成按时间衰减的简单特征，具备足够独立赛事后再测。只有暴露特征有可靠增益且顺序信息有独立价值，才考虑恢复网络开发。

## 复现与原始清单

在 HANDOFF 的 CPU 环境运行 `python -X utf8 -m scripts.async_ct.audit_observability`。只读前缀 SHA-256 白名单、隔离快照、静态锚点和清洗表结构，内存处理，无解包落盘。下方为脚本输出。路径公共前缀为 `cs2-s-tier-demos-member-a/memberA_E01_Intel_Extreme_Masters_Sydney_2023/E01_Intel_Extreme_Masters_Sydney_2023/`，两目录前分别加 `2367122/`、`2367123/`。截断成员缺 footer，不能推断其 schema 或覆盖。

<details>
<summary>展开全部 22 个文件、完整列名、Arrow 类型和非空率</summary>

名义 64 tick/s。按 tick、start_tick 或 rounds.start 的相邻不同时间差计。ticks 与活动实体轨迹是逐 tick 表，Mirage 149,904 个相邻时刻中 149,880 对相隔 1 tick，含跨局间断。其余为不定频事件或回合表，中位间隔不代表固定采样周期。JSON 每图一份。列按类型与非空率分组，分数为非空行/总行，按 Arrow 顶层 null 统计。相同只列一次，不同按 Mirage / Inferno 排列，ticks 仅 Mirage。

|目录|文件|声明字节|行或已存字节|独立时刻|中位间隔 tick|
|---|---|---:|---:|---:|---:|
|m1_de_mirage|bomb.parquet|7747|122|122|655.0|
|m1_de_mirage|damages.parquet|76526|591|572|13.0|
|m1_de_mirage|footsteps.parquet|672900|18825|14365|5.0|
|m1_de_mirage|grenades.parquet|2748184|1861531|147838|1.0|
|m1_de_mirage|header.json|463|1|-|-|
|m1_de_mirage|infernos.parquet|22541|78|78|898.0|
|m1_de_mirage|kills.parquet|62122|143|143|425.5|
|m1_de_mirage|rounds.parquet|6016|21|21|7163.5|
|m1_de_mirage|shots.parquet|134404|3222|3101|6.0|
|m1_de_mirage|smokes.parquet|25604|113|113|576.5|
|m1_de_mirage|ticks.parquet|20584452|1499050|149905|1.0|
|m1_de_inferno|bomb.parquet|6864|89|89|391.0|
|m1_de_inferno|damages.parquet|60925|392|356|13.0|
|m1_de_inferno|footsteps.parquet|456295|12663|9327|5.0|
|m1_de_inferno|grenades.parquet|1830054|1573875|94295|1.0|
|m1_de_inferno|header.json|464|1|-|-|
|m1_de_inferno|infernos.parquet|22368|73|73|474.5|
|m1_de_inferno|kills.parquet|55322|84|83|251.0|
|m1_de_inferno|rounds.parquet|5818|14|14|7922.0|
|m1_de_inferno|shots.parquet|92447|2095|2027|6.0|
|m1_de_inferno|smokes.parquet|21760|66|66|751.0|
|m1_de_inferno|ticks.parquet|13026653|截断 6621184|-|-|

**bomb**

- `int32 100%`　`tick`
- `large_string 100%`　`event`、`name`
- `float 100%`　`X`、`Y`、`Z`
- `uint64 100%`　`steamid`
- `large_string 9/122 / large_string 7/89`　`bombsite`
- `uint32 100%`　`round_num`

**damages**

- `int32 100%`　`armor`、`dmg_armor`、`dmg_health`、`health`、`tick`、`victim_armor`、`victim_health`、`dmg_health_real`
- `float 580/591 / float 388/392`　`attacker_X`、`attacker_Y`、`attacker_Z`、`attacker_pitch`、`attacker_yaw`
- `double 580/591 / double 388/392`　`attacker_active_weapon`、`attacker_armor`、`attacker_current_equip_value`、`attacker_health`、`attacker_steamid`
- `bool 580/591 / bool 388/392`　`attacker_has_defuser`、`attacker_has_helmet`、`attacker_is_walking`、`attacker_spotted`
- `list<element: string> 580/591 / list<element: string> 388/392`　`attacker_inventory`
- `large_string 580/591 / large_string 388/392`　`attacker_place`、`attacker_name`、`attacker_side`
- `large_string 100%`　`ct_side`、`hitgroup`、`t_side`、`victim_place`、`victim_name`、`victim_side`、`weapon`
- `float 100%`　`victim_X`、`victim_Y`、`victim_Z`、`victim_pitch`、`victim_yaw`
- `uint32 100%`　`victim_active_weapon`、`victim_current_equip_value`、`round_num`
- `bool 100%`　`victim_has_defuser`、`victim_has_helmet`、`victim_is_walking`、`victim_spotted`
- `list<element: string> 100%`　`victim_inventory`
- `uint64 100%`　`victim_steamid`

**footsteps**

- `large_string 100%`　`ct_side`、`t_side`、`player_place`、`player_name`、`player_side`
- `float 100%`　`duration`、`player_X`、`player_Y`、`player_Z`、`player_pitch`、`player_yaw`
- `int32 100%`　`radius`、`tick`、`player_armor`、`player_health`
- `bool 100%`　`step`、`player_has_defuser`、`player_has_helmet`、`player_is_walking`、`player_spotted`
- `uint32 100%`　`player_active_weapon`、`player_current_equip_value`、`round_num`
- `list<element: string> 100%`　`player_inventory`
- `uint64 100%`　`player_steamid`

**grenades**

- `uint64 100%`　`thrower_steamid`
- `large_string 100%`　`thrower`、`grenade_type`
- `int32 100%`　`tick`、`entity_id`
- `float 207911/1861531 / float 123084/1573875`　`X`、`Y`、`Z`
- `uint32 100%`　`round_num`

**header**

- `bool 100%`　`allow_clientside_entities`、`allow_clientside_particles`
- `str 100%`　`demo_version_guid`、`client_name`、`fullpackets_version`、`demo_file_stamp`、`map_name`、`patch_version`、`server_name`、`addons`、`demo_version_name`、`game_directory`

**infernos**

- `int64 100%`　`entity_id`、`start_tick`、`end_tick`、`thrower_active_weapon`、`thrower_armor`、`thrower_current_equip_value`、`thrower_health`、`thrower_steamid`
- `double 100%`　`thrower_X`、`thrower_Y`、`thrower_Z`、`thrower_pitch`、`thrower_yaw`、`X`、`Y`、`Z`
- `bool 100%`　`thrower_has_defuser`、`thrower_has_helmet`、`thrower_is_walking`、`thrower_spotted`
- `list<element: string> 100%`　`thrower_inventory`
- `large_string 100%`　`thrower_place`、`thrower_name`、`thrower_side`
- `uint32 100%`　`round_num`

**kills**

- `bool 100%`　`assistedflash`、`attackerblind`、`headshot`、`noreplay`、`noscope`、`thrusmoke`、`victim_has_defuser`、`victim_has_helmet`、`victim_is_walking`、`victim_spotted`
- `float 44/143 / float 30/84`　`assister_X`、`assister_Y`、`assister_Z`、`assister_pitch`、`assister_yaw`
- `double 44/143 / double 30/84`　`assister_active_weapon`、`assister_armor`、`assister_current_equip_value`、`assister_health`、`assister_steamid`
- `bool 44/143 / bool 30/84`　`assister_has_defuser`、`assister_has_helmet`、`assister_is_walking`、`assister_spotted`
- `list<element: string> 44/143 / list<element: string> 30/84`　`assister_inventory`
- `large_string 44/143 / large_string 30/84`　`assister_place`、`assister_name`、`assister_side`
- `float 142/143 / float 100%`　`attacker_X`、`attacker_Y`、`attacker_Z`、`attacker_pitch`、`attacker_yaw`
- `double 142/143 / uint32 100%`　`attacker_active_weapon`、`attacker_current_equip_value`
- `double 142/143 / int32 100%`　`attacker_armor`、`attacker_health`
- `bool 142/143 / bool 100%`　`attacker_has_defuser`、`attacker_has_helmet`、`attacker_is_walking`、`attacker_spotted`
- `list<element: string> 142/143 / list<element: string> 100%`　`attacker_inventory`
- `large_string 142/143 / large_string 100%`　`attacker_place`、`attacker_name`、`attacker_side`
- `double 142/143 / uint64 100%`　`attacker_steamid`
- `large_string 100%`　`ct_side`、`hitgroup`、`t_side`、`victim_place`、`victim_name`、`victim_side`、`weapon`、`weapon_fauxitemid`、`weapon_itemid`、`weapon_originalowner_xuid`
- `float 100%`　`distance`、`victim_X`、`victim_Y`、`victim_Z`、`victim_pitch`、`victim_yaw`
- `int32 100%`　`dmg_armor`、`dmg_health`、`dominated`、`penetrated`、`revenge`、`tick`、`victim_armor`、`victim_health`、`wipe`
- `uint32 100%`　`victim_active_weapon`、`victim_current_equip_value`、`round_num`
- `list<element: string> 100%`　`victim_inventory`
- `uint64 100%`　`victim_steamid`

**rounds**

- `uint32 100%`　`round_num`
- `int32 100%`　`start`、`freeze_end`、`end`、`official_end`
- `large_string 100%`　`winner`、`reason`、`bomb_site`
- `double 8/21 / double 7/14`　`bomb_plant`

**shots**

- `large_string 100%`　`ct_side`、`t_side`、`player_place`、`player_name`、`player_side`、`weapon`
- `bool 100%`　`silenced`、`player_has_defuser`、`player_has_helmet`、`player_is_walking`、`player_spotted`
- `int32 100%`　`tick`、`player_armor`、`player_health`
- `float 100%`　`player_X`、`player_Y`、`player_Z`、`player_pitch`、`player_yaw`
- `uint32 100%`　`player_active_weapon`、`player_current_equip_value`、`round_num`
- `list<element: string> 100%`　`player_inventory`
- `uint64 100%`　`player_steamid`

**smokes**

- `int64 100%`　`entity_id`、`start_tick`
- `double 105/113 / double 56/66`　`end_tick`
- `double 112/113 / double 100%`　`thrower_X`、`thrower_Y`、`thrower_Z`、`thrower_pitch`、`thrower_yaw`
- `double 112/113 / int64 100%`　`thrower_active_weapon`、`thrower_armor`、`thrower_current_equip_value`、`thrower_health`、`thrower_steamid`
- `bool 112/113 / bool 100%`　`thrower_has_defuser`、`thrower_has_helmet`、`thrower_is_walking`、`thrower_spotted`
- `list<element: string> 112/113 / list<element: string> 100%`　`thrower_inventory`
- `large_string 112/113 / large_string 100%`　`thrower_place`、`thrower_name`、`thrower_side`
- `double 100%`　`X`、`Y`、`Z`
- `uint32 100%`　`round_num`

**ticks**

- `list<element: string> 100%`　`inventory`
- `double 100%`　`health`、`active_weapon`、`armor`、`current_equip_value`
- `bool 100%`　`has_defuser`、`has_helmet`、`spotted`、`is_walking`
- `large_string 100%`　`place`、`side`、`name`
- `float 100%`　`X`、`pitch`、`Y`、`Z`、`yaw`
- `int32 100%`　`tick`
- `uint64 100%`　`steamid`
- `uint32 100%`　`round_num`

</details>
