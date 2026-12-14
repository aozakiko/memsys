# 第 12–13 周｜机制对照与问答评测 V7

从仓库根目录运行，使用 Python 3.13、CPU、Faiss 1.16.1。模型目录分别为 阶段03_系统实现/models/bge-small-zh-v1.5 和 bge-small-en-v1.5，含本地 safetensors、分词器和 download_manifest.json。中文模型修订 7999e1d3359715c523056ef9478215996d62a620，英文 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a。短答案采用 Qwen2.5-0.5B-Instruct，修订 7ae557604adf67be50417f59c2c2f167def9a775。

先按 [V6 数据说明](../v6/README.md) 构建完整数据目录 release-v6。初次使用运行 V2 合成集生成器；已有数据的实验直接使用原目录。每次实验创建新输出目录，以下示例为 run-v7。

```powershell
python -m pip install './阶段03_系统实现[test,hnsw]' -r 阶段03_系统实现/requirements-neural-tested.txt matplotlib
python 阶段04_实验评测/v2/generate_dataset_v2.py
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$v7 = '阶段04_实验评测/v7'
python -X utf8 "$v7/index_bench.py" run-v7/index
python -X utf8 "$v7/campus_bench.py" run-v7/campus --index run-v7/index --folder release-v6
python -X utf8 "$v7/public_bench.py" run-v7/public --index run-v7/index --folder release-v6
python -X utf8 "$v7/forget_bench.py" run-v7/forget
python -X utf8 "$v7/weight_probe.py" run-v7/weights
python -X utf8 "$v7/regression.py" run-v7/regression --campus run-v7/campus --folder release-v6
python -X utf8 "$v7/campus_qa.py" run-v7/qa --campus run-v7/campus --regression run-v7/regression --folder release-v6 --model path/to/Qwen2.5-0.5B-Instruct
python -X utf8 "$v7/verify.py" run-v7 --plot
```

1. index：V2 合成校园共享记录池，单位化中文 BGE，IndexFlatIP 为前十参照，按开发集 Recall@10 ≥ 0.95 筛选后优先序列化大小、P99、参数序；若全低于目标则优先最高召回。冻结后独立跑测试和固定种子的高维随机压力负载。每条查询重复三次。图调用独立于服务过滤、编码和回退。
2. campus：按事件前缀调用 ingest，V1 课程规则，开发集 4 种 K × 4 种证据门槛，依次最大化干净完整题数、负例空包数、完整题数、最小化平均字节。固定参数后测试。full 为各题首次调用，其他消融共用热缓存。generic 使用通用规则与当前时刻；lsh 使用相同课程规则和另一索引。关闭向量候选后仍保留排序中的语义相似度。
3. public：LoCoMo 组内共享原轮次，以情节写入，关闭去重，英文 BGE，Top5、每路 12、预算 6000 UTF-8 字节。LongMemEval 会话级 BM25 前五，对照回答时可见和完整历史。评分分别列出普通、拒答或对抗及复核题。
4. forget 与 weights：固定时间、稳定 ID，哈希特征隔离机制。比较同一回放下的常规和归档查询；单因素探针固定其他三项的比例，分别记录 7 个档位在 12 组中的首位变化。
5. regression：复用原参数和同一批样本，单列新版课程规则修复结果。qa：按已命中事件 ID 还原原始发言，按会话和时点校验，生成后再比对答案。相同提示复用一次贪心输出。精确匹配采用 NFKC、去首尾空白和末尾句号。
6. verify：检查样本覆盖、召回、预算、策略配对和答案汇总，输出原始结果 SHA-256 清单。可选图表使用中文字体。各组的输入规模、时间和原始记录详见本地 json/jsonl。
