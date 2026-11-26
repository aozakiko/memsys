# 第二轮：真实嵌入与更困难的检索验证

本目录是新增实验轮，不覆盖第一轮数据、结果或验收记录。正式汇总优先选 `completed` 且首尾源码一致的记录；运行期间仅未调用的抽取/生成模块发生补丁时，保留原 `provisional_source_changed` 状态，并通过 `dependency_audit.json` 单独核验实际检索依赖未变，不覆盖原始状态或声称全部源码未变。开发烟测不进入正式汇总。

## 数据与评价范围

- 校园V2：18组/1962主事件，另18条异用户同名记录；开发6组96题、测试12组192题，共288题。每组有96条同主题随机干扰，覆盖同义改写、图两跳、标识符、更新/历史、多值并列、显式否定、过期/私有/未知及固定预算扫描。
- 数据在运行升级系统前生成与冻结，`events.jsonl`、`queries.public.jsonl`、`labels.private.jsonl`分开保存。模型/存储调用不读取私有标签；检索结束后才加载标签计分。
- 输入仍为带明确三元组的合成事件，不测自然语言抽取，不是独立人工标注，也不是LLM问答。证据召回、完整证据率、约束违反和负例空包率各自报告；负例空包率不冒充模型拒答率。
- 相同用户的对话不拆分开发/测试。参数与预算变换预先固定，不按测试分数选最优结果或修改标签。

## 公开数据

`acquire_longmemeval.py`以作者 `xiaowu0162/longmemeval-cleaned` 固定revision下载，镜像只是传输渠道，LFS SHA-256用于全文核验。保留作者数据卡声明的MIT许可及原始元数据。原始LongMemEval库已由作者标为deprecated，本轮不能把cleaned版、小样本或oracle条件写成原论文全量成绩。

LoCoMo的作者GitHub源在本机解析失败，相关README、许可与数据请求失败均保存在 `public_sources/download_manifest.json`；未使用任意第三方加工版冒充原版，也没有LoCoMo分数。LongMemEval原始整文件下载曾挂起，后用固定revision的HTTP分段下载，逐段核对Content-Range并以作者Git-LFS全文SHA-256验收；此前失败/中止记录继续保留。

`prepare_public_v2.py`按 `SHA256(question_id)` 升序固定前20题，不按运行结果挑选。每会话完整文本分为1600字符块；所有原始会话ID改为不透明哈希，防止 `answer_*` 前缀泄漏。`answer`、`answer_session_ids`、turn内 `has_answer` 均不进入存储/检索输入。公开评价是“支持会话召回”代理：来自支持会话的一块未必含答案，不能替代逐答案准确率和官方评审。

来源20题的6639块中有818块晚于提问时间，涉及4题，其中3题的5个支持会话也在未来。保留 `question_date_cutoff` 时间截止诊断，并新增 `full_haystack`：复制同一冻结数据库、复用持久化文档嵌入，仅将 `as_of` 改为max(提问日期,来源会话日期)，`now`保持提问日期，来源日期/内容/金标签不变。两种条件同时报告；不删除不可达题以提高分数。后者更接近完整历史输入，但仍是本地分块/排序后的代理检索，不是官方QA评测。详情见 `public_prepared/s_cleaned/protocol_audit.json`。

## 运行

使用 Python 3.11 或更新版本（原轮使用 3.13.5）。本目录公开仓库仅同步脚本；校园预研数据可在独立检出运行 `python 阶段04_实验评测/v2/generate_dataset_v2.py` 生成，公开数据和运行结果需另行准备。以下命令从根目录执行，模型路径按实际安装目录替换。重跑旧指标须使用原冻结源码；新 `event_time` 字段会影响预算。

```powershell
python -m pytest 阶段04_实验评测/v2/test_protocol_v2.py -q
python -X utf8 阶段04_实验评测/v2/run_v2.py campus --backend hash --split test --tokenizer-path 阶段03_系统实现/models/Qwen2.5-0.5B-Instruct
python -X utf8 阶段04_实验评测/v2/run_v2.py campus --backend bge --split test --tokenizer-path 阶段03_系统实现/models/Qwen2.5-0.5B-Instruct
python -X utf8 阶段04_实验评测/v2/run_v2.py public --backend bge --condition s_cleaned --embedding-path 阶段03_系统实现/models/bge-small-en-v1.5 --query-prefix "Represent this sentence for searching relevant passages: " --tokenizer-path 阶段03_系统实现/models/Qwen2.5-0.5B-Instruct --variants full,vector_only,lexical_only
python -X utf8 阶段04_实验评测/v2/run_public_full_history_v2.py --source-run 阶段04_实验评测/v2/results/20261126_210716_public_bge_62f764
python -X utf8 阶段04_实验评测/v2/run_scale_final.py --sizes 1000,10000 --repeats 3 --queries 100 --warmup 5 --checkpoint-every 1000
python -X utf8 阶段04_实验评测/v2/run_query_revalidation_v2.py --source-run 阶段04_实验评测/v2/results/20261126_212128_scale_hash_20c3d1
python -X utf8 阶段04_实验评测/v2/build_report_v2.py
python -X utf8 阶段04_实验评测/v2/verify_results_v2.py
```

`generate_dataset_v2.py`是可审计生成器；已冻结数据不应在看见测试结果后重新生成或修改金标签。重跑结果会新建独立目录，不覆盖旧结果。公共源最初一次运行因合法JSON字符串中的U+2028等字符被 `splitlines()` 误分行而失败，修复为仅按LF读取；失败记录保留，Unicode回归用例已加入协议测试。

所有路由对照使用同一状态、同一预算和相同最终排序公式，只开关候选通路/MMR。不能将 `lexical_only` 自动称作“按BM25分数最终排序”：候选来自BM25，最终排序仍是任务书四因子。这是候选通路消融，而不是完整不同检索器的排行榜。

用真实Qwen分词器时，将校园预设的1200/2400/3600/4800字节预算标称值固定映射为256/512/768/1024 token，不以测试结果调整。不同单位的实验不能直接并表当作同预算提升。公开检索token预算默认4096、top_k默认5，完整包的元数据和引用信息计入预算。

规模实验使用hash/BM25，未计入神经文档编码；每次写入都保留WAL与段文件fsync确认。`checkpoint_every=1000`与旧轮64不同。每个新库单列索引建立/首查询，再做5次预热与100次计时查询，六轮在同一进程顺序运行，并非六次独立进程冷启动；主代理在此窗口暂停神经推理，后台文件/下载仍可能存在。1万与10万规模不能通过外推互相代替，100样本P99也不构成高并发尾延迟验收。

原规模运行只保存每轮延迟汇总，没有逐点样本。为补充可复核性，新增 `query_only_revalidation_hash` 独立实验：复制原六库、未重做写入，重新进行每库5次预热和100次定时查询，将每个查询key、latency_ms和ANN回退写入 `latency_samples.jsonl`，并保存源码和原库/副本前后文件哈希。新P99属于这次只读查询复核，不替换原写入实验的P99。`verify_results_v2.py`从600个保存值独立重算均值与P50/P95/P99。
