# 面向智能体的长期记忆存储系统

毕业设计的代码仓库。系统实现段式文件、预写日志、检查点、单写者和快照读，以及记忆写入、混合检索、归档和时间线演示。默认离线，使用规则抽取、字符哈希向量与 BM25；本地 BGE、Qwen 和对应的分词器可选。第四轮在整轮写入事务之上加入按权限和快照分区的有效期索引，以及可选的混合排序和证据门槛。

维护命令可以按主题合并情节记录，保留完整摘录、来源和有效区间。启用方式为 `maintain --consolidate`，参数见[维护 API](阶段03_系统实现/docs/API.md#生命周期与诊断)。

## 运行

需要 Python 3.11 或更新版本。默认演示不需要额外依赖。

```powershell
cd '阶段03_系统实现'
python -X utf8 -m memory_system --data demo_data demo
python -X utf8 -m memory_system --data demo_data serve --port 8765
```

在浏览器打开 `http://127.0.0.1:8765`。服务只在回环地址运行，用户和会话字段用于演示隔离，没有用户认证。真实模型配置和 API 见[实现说明](阶段03_系统实现/README.md)。

[第 14 周演示指南](阶段03_系统实现/docs/生命周期演示.md)：逐步查看课程通知的写入、访问、改期、历史查询、归档和恢复；在记忆工作台自行写入、检索、筛选事件。支持导出单文件离线回放。

## 验证和复现

[第 11 周数据与标注](阶段04_实验评测/v6/README.md)提供校园对话、LongMemEval 和 LoCoMo 的冻结清单生成、回放和标签校验。开发集回放从原始对话调用存储服务。

[第 12–13 周对照实验](阶段04_实验评测/v7/README.md)提供 Faiss HNSW 选参、校园回放、公开证据检索、遗忘与权重对照、短答案生成及逐题核验入口。安装 `.[hnsw]` 可在服务中选择 HNSW。

从仓库根目录执行：

```powershell
python -m pip install './阶段03_系统实现[test]' numpy tokenizers
python -m pytest -q '阶段03_系统实现/tests'
python '阶段04_实验评测/v3/run_atomic_recovery.py' --seed 20261126 --random-trials 12 --output atomic-recovery-repeat.json
python '阶段04_实验评测/v4/run_temporal_benchmark.py' --output temporal-repeat
python '阶段04_实验评测/v4/verify_temporal_benchmark.py' temporal-repeat
python '阶段04_实验评测/v5/run_consolidation.py' --output consolidation-repeat.json
```

故障注入和时序对照使用合成记忆和临时目录。第二轮[评测脚本](阶段04_实验评测/v2/README.md)保留在同一目录结构下；原始数据、私有标签、已生成结果和冻结版本留在本地工作区。第三轮记忆包增加时间字段，预算和排名比较需按版本分别报告。[第四轮评测](阶段04_实验评测/v4/README.md)先在开发集选配置，再运行基线和冻结配置的测试集对照。

## 代码同步

`main` 是阶段验收后的代码分支。先运行相关测试，用 `git status` 和 `git diff --cached` 检查将要提交的内容，提交后运行 `powershell -ExecutionPolicy Bypass -File scripts/sync-code.ps1`。脚本通过普通推送更新 `main`，然后核对远端提交号；遇到远端更新时应先合并或变基。无需上传模型、对话数据、学校材料、论文或凭据。
