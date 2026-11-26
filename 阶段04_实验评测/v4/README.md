# V4 校园检索验收复现

这一轮评价的是结构化合成记忆的证据检索。沿用 V2 冻结划分：开发 6 组 96 题、测试 12 组 192 题，按用户隔离。V2 的测试结果已有记录，因此本轮测试只是配置选择时的保留集，不能当作全新的独立评估。指标不等同于自由文本抽取正确率、最终问答或拒答准确率。

`protocol_v4.json` 明确 6 个候选配置和排序优先顺序。开发条件下只解码开发题标签；测试命令先读取冻结清单，核验开发结果哈希和选出的参数，完成检索后验证原始标签文件并解码测试标签。公开检索输入不会带入金标签。受控制的合成 UUID 使同样分数时的排序和序列化长度可复跑，不改变实际存储的 ID 生成。

从仓库根目录执行，需要 Python 3.11+。先准备 V2 数据和指定的本地模型；如果在干净检出中没有 V2 数据，执行 `python 阶段04_实验评测/v2/generate_dataset_v2.py`，不要在已有冻结数据的目录内重生成。中文 BGE 和 Qwen2.5-0.5B-Instruct 的同版本本地模型及分词器准备见系统实现文档。

```powershell
$run = '阶段04_实验评测/v4/results/campus_repeat'
$qwenTokenizer = '阶段03_系统实现/models/Qwen2.5-0.5B-Instruct'
python -X utf8 -m pytest -q '阶段04_实验评测/v4/test_protocol_v4.py'
python -X utf8 '阶段04_实验评测/v4/run_retrieval_v4.py' dev --output $run --tokenizer-path $qwenTokenizer
python -X utf8 '阶段04_实验评测/v4/run_retrieval_v4.py' test --output $run --tokenizer-path $qwenTokenizer
python -X utf8 '阶段04_实验评测/v4/verify_retrieval_v4.py' $run
```

两次命令都用同一套模型。`--embedding-path` 可显式指定 BGE 中文本地目录；`--backend hash` 可在本地另开目录做无神经模型的诊断，不与冻结 BGE 指标混用。测试只比较基线和开发集所选配置，逐题对两种时效筛选方式交换先后，保留检索和筛选逐点毫秒数。合成数据的规模与单线程查询条件不构成服务 P99 保证。

评测输出目录包括 `dev_queries.jsonl`、`dev_summary.json`、`freeze.json`、`test_queries.jsonl` 和 `test_summary.json`。保存未命中、误空包、证据损失、越界检查和预算检查；不会覆盖已有同名记录。实验的结果和数据留在本地，不上传 Git。

## 时间索引对照

另用 1 千、1 万条合成持久化记录测量哈希向量与 BM25，运行以下脚本。每个规模同时测量高选择性的历史时间点和较宽的当前日期，先预热再交替调用扫描和索引。同一对照固定快照、问题、预算，验证返回内容及快照不变。独立核验从逐点 JSONL 重算分位数并比对成对响应指纹。

```powershell
python '阶段04_实验评测/v4/run_temporal_benchmark.py' --output temporal-repeat
python '阶段04_实验评测/v4/verify_temporal_benchmark.py' temporal-repeat
```
