# 核心 API 与实验接口

第 14 周网页接口：`POST /api/replay` 传入 JSON 空对象，在独立临时库运行课程回放，返回六步操作、版本、事件、同一时点的检索结果和重启核对序号。`GET /api/view?user=u&session=s` 从同一已提交快照返回当前作用域的记录和事件，省略向量与归档文件名。`GET /api/timeline` 支持同样的作用域参数及可选的 `memory_id`。工作台默认使用 StudyExtractor，显式配置模型抽取时沿用该配置。见[演示说明](生命周期演示.md)。

构造器可选 `ann_backend="hnsw", hnsw_m=16, ef_construction=100, ef_search=64`，对应命令行 `--ann-backend hnsw --hnsw-m 16 --ef-construction 100 --ef-search 64`，安装方式见 [V7](../../阶段04_实验评测/v7/README.md)。默认仍为 LSH。Faiss 图按快照、用户和会话在内存中重建，采用单位向量内积；M 控制连接规模，ef_construction 与 ef_search 分别控制建图和查询的搜索宽度。服务先取最多 max(candidate_count, ef_search) 个候选，再按可见区间过滤；候选不足且 exact_fallback=True 时，在可见集合内精确打分。查询返回 ann.backend、candidates、exact_fallback 和三个图参数。

校园助手可注入 `from memory_system.course import StudyExtractor, history_at`，使用 `MemoryStore(path, extractor=StudyExtractor())`。同一进程、同一会话内，先写入选课或返回课程的表述，再写入含完整日期的实验通知。通知时间标记版本起点，提交日期作为客体与事件时间。带“第几次”的实验以限定条件区分。查历史时将带时区的 ISO 时间传给 `as_of=history_at(question, now)`，函数按东八区解析明确的记录日期，最晚取当前时间。

第二轮补充（2026-11-26）：`MemoryStore`增加`embedder`对象注入、`vector_backend='transformers'`及`embedding_model_path`、`lexical_backend='bm25'|'overlap'`、`default_tokenizer`。默认字面后端现为真实BM25，旧结果用overlap，不将两版分数混用。新增`precompute_embeddings(texts)`只做文档向量批量预计算，不创建持久记录。查询若配置编码器的`encode_query`会使用查询入口，与文档缓存分离；返回新增`tokenizer`和`lexical`诊断。

`write(...,uncertain=True)`将新候选放入pending且不替代/去重已确认事实；`ingest`对抽取器的不确定标志或confidence<0.5执行相同确定性准入规则。默认规则相对时间以UTC+08:00锚定，只覆盖有限语法，复杂指代和时间不能据此声称已解决。神经抽取器使用原文作证据，并只对当前客体所属子句做否定规范化。

可选`generation.TransformersGenerator`、`EvidenceQA`与`TransformersExtractor`仅从显式本地目录加载模型。`EvidenceQA.answer(store,user,session,question,memory_budget=1000,max_new_tokens=96,**query_options)`真实生成并检查完整chat预算，结果中的`faithfulness_verified=False`表示没有自动完成语义忠实性评价。配置生成器后Web支持`POST /api/answer`，text为问题；未配置时明确报错。

真实模型启动/缓存/版本及边界详见[语义模式与生成问答](语义模式与生成问答_v2.md)。下方签名与本轮实现对应；JSON仅演示基础字段。

```python
from memory_system import MemoryStore
with MemoryStore('run_data', checkpoint_every=64, segment_bytes=2_000_000) as store:
    written = store.write('user-01', 'session-01', '我现在住在武汉',
                          subject='user-01', predicate='居住城市', object='武汉',
                          valid_from='2026-11-01', correction=True)
    package = store.query('user-01', 'session-01', '居住城市',
                          token_budget=5000, record_access=False)
```

## 写入

`write(user_id,session_id,content, *, kind='fact', subject='',predicate='',object='',valid_from=None,valid_to=None,shared=False,correction=False,permanent=False,protected=False,importance=0.5,confidence=1.0,topic='',condition='',now=None,deduplicate=True,resolve_conflicts=True,semantic_dedup=False,multi_valued=None,negated=False,uncertain=False,event_time=None)`

返回 `{id,memory_id,action,seq,memory}`。`action` 为 `inserted/duplicate/updated/pending_conflict/pending_extraction`。`multi_valued=None`时按构造器的多值关系集合判定；`negated`保存否定事实；`uncertain=True`进入pending且不覆盖已确认条目。无 `valid_from` 时取写入时刻；`now` 与构造器的 `clock` 用于可复现机制测试。

第三轮：`ingest(user_id,session_id,text,**options)` 先完成抽取及候选校验，再对同轮候选确定性去重和处理冲突，提交一次事务。返回 `{extractor,seq,results}`；各候选行共享同一序号。候选行的 `action` 表示在本轮规划时执行的操作，`memory` 为对应 ID 在该轮提交后的状态。空候选不会增加持久序号。写入响应丢失时，已刷盘的完整事务仍可能在重启后出现；调用方不得将未收到响应当成回滚证明。

`event_time` 是可选的独立发生时间，未知或旧记录缺字段时返回 `null`。列表、写入结果和记忆包均用 UTC ISO 格式返回已知值，已知值也可出现在生命周期事件中；时间线的 `at` 仍为操作时刻。`as_of` 仍按 `[valid_from, valid_to)` 筛选，`event_time` 元数据计入记忆包预算。命令行 `write --event-time ...` 与 `POST /api/write` 的 `event_time` 可显式传入。

## 查询

`query(user_id,session_id,text, *, as_of=None,top_k=8,token_budget=1000,entity=None,hops=2,weights=(.55,.2,.15,.1),include_archived=False,record_access=True,enable_semantic=True,enable_lexical=True,enable_structure=True,enable_mmr=True,semantic=None,lexical=None,structure=None,mmr=None,candidate_count=40,half_life_days=30,decay_mode='half_life',exact_fallback=True,tokenizer=None,mmr_lambda=.75,now=None,snapshot=None,temporal_backend='indexed',route_weight=0.0,min_evidence=None)`

`semantic/lexical/structure/mmr`为对应`enable_*`参数的兼容别名；值非None时覆盖对应开关。

第四轮默认 `temporal_backend='indexed'`，也可传 `'scan'` 做逐条扫描对照。两者按同一快照和同一 `[valid_from, valid_to)` 过滤；`temporal` 返回后端、允许入候选的记录数和过滤耗时。该耗时可能包含首次索引构建，不包含整体检索。`event_time` 是内容元数据，不决定此权限与时效过滤。

第16周修订：读取时点优先取 `as_of`，其次取 `now`，最后使用实例时钟。当前和历史请求均按有效区间选择已发布的活跃或被取代版本。预定更正的旧值在交接前仍可查询，冲突归档在有效期结束后执行。结构路按快照身份、用户、会话与归档开关缓存实体邻接表；指定 `entity` 可直接定位起点，扩展每条边前核对时效与可见性。显式 `include_archived=True` 按压缩原文还原两端实体。

`route_weight` 为 `[0,1]`，将部分语义相关性与字面及图路径信号混合，默认 `0.0` 保留原四项排序行为。可选 `min_evidence` 为 `[0,1]`；直接证据不足时返回空记忆包。图路径本身不能满足门槛。启用任一选项时返回 `ranking` 诊断，未启用时不改变包的计量字段；直接证据分不表示答案概率，空包也不等于生成模型拒答。上述参数可在 `POST /api/query` 的 JSON 中传入。

返回：

```json
{"snapshot_seq": 1, "memories": [{"id": "...", "content": "...", "kind": "fact",
 "subject": "...", "predicate": "...", "object": "...", "valid_from": "...",
 "valid_to": null, "event_time": null, "version": 1, "sources": ["session-01"], "score": 0.8,
 "score_components": {"relevance": 1.0, "importance": 0.5, "recency": 1.0, "access": 0.0},
 "routes": ["vector", "lexical", "structure"]}], "used_tokens": 500,
 "token_budget": 1000, "budget_method": "conservative_utf8_bytes_not_model_tokens",
 "embedding_backend": "lexical_hash_not_semantic", "ann": {"exact_fallback": true},
 "latency_ms": 1.2, "candidate_count": 1, "index_version": 1}
```

上述数字只是结构示例，不是实验结果。未向构造器或本次查询配置tokenizer时，`used_tokens`按UTF-8字节代理计数，须结合`budget_method`解读；有真实tokenizer时才是模型token数。`record_access=False` 保证测试查询不增加持久序号。`snapshot()` 返回不可变 `Snapshot(seq,index_version,memories,events,archive_cache)`；向 `query(snapshot=...)` 传入它可固定历史读取视图。

## 生命周期与诊断

- `maintain(user_id,session_id, *, max_active=200,half_life_days=30,idle_days=30,enable_time=True,enable_capacity=True,enable_conflict=True,now=None,lru_k=2,consolidate=False,summary_min=3,topic=None,shared=False,summary_max_chars=400,summary_trigger_tokens=None)`：按分区维护记忆。每组至少两条合格情节，条数达到 `summary_min` 或正文开销达到 `summary_trigger_tokens` 时尝试合并。正文开销的单位见 `summary_cost_unit`，配置分词器时使用词元，否则使用 UTF-8 字节数。完整摘录超过 `summary_max_chars` 时，由其他已启用的遗忘规则继续处理原记录。结果包含归档 ID、摘要 ID、活跃数量、容量差额及各组的 `summary_checks`。检索包中摘要的 `summary_of` 可追溯至原记录。
- `restore(memory_id,user_id,session_id, *, now=None)`：恢复压缩原文的原状态；原状态是被替代项时仍为被替代，不重新作为当前事实。
- `delete(memory_id,user_id,session_id)`：删除本条和依赖摘要，并压缩当前持久层；旧在途快照仍可完成读取。
- `timeline(user_id,session_id,memory_id=None)`：按可见作用域返回生命周期事件，默认最多保留 10000 条；事件不包含原文。
- `list_memories(user_id,session_id,include_archived=True)`：返回当前可见元数据。
- `stats()`：返回 `seq/index_version/count/active/statuses/bytes_by_type/active_content_bytes/index_ids/embedding_backend/recovery_seconds`。
- `checkpoint()`：刷盘并压缩当前状态，返回 `seq/memories`；`close()` 会建立检查点并释放写锁。

### 周期检查点

默认同步保存。设置 `MemoryStore(path, checkpoint_every=64, background_checkpoint=True)` 后，每次提交先同步写入 WAL 和数据段、发布快照。达到周期时，单个工作线程将固定快照写入临时文件，前台从新数据段继续写。发布检查点时持有写锁，原子替换检查点后，删除固定时已有的数据段，并用边界之后的 WAL 内容原子替换日志。磁盘格式兼容同步模式。

- `stats()["checkpoint"]`：`background` 表示是否配置后台模式，`target` 为正在保存的提交号（空闲时为 None），`published` 为已发布提交号，`failed` 表示后台任务失败。写入超过一个周期时，线程完成当前任务后合并保存最新快照。
- `wait_for_checkpoint(timeout=None)`：等待已调度的周期任务完成，返回已发布提交号，超时抛出 `TimeoutError`。需要覆盖未达到周期的写入时调用 `checkpoint()`。
- 显式保存、删除和关闭等待已有任务结束，再同步保存当前状态。后台写入失败通过等待、后续请求和关闭报告，释放目录后重新打开可从持久日志恢复。

## 故障注入

仅在专门测试子进程中设置环境变量 `MEMORY_SYSTEM_CRASH_AT`：

`after_wal_fsync`、`after_segment_fsync`、`after_publish`、`checkpoint_before_replace`、`checkpoint_after_replace`、`checkpoint_after_segments`、`checkpoint_after_wal`。

命中后 `os._exit(77)`，不会执行清理函数。每个进程自行将收到的写入确认记到独立 ACK 文件，恢复后逐项核对，不把已开始但未确认的请求当作丢失。以上确定点测试需另配随机时刻强制终止实验，后者由阶段04脚本实施。
