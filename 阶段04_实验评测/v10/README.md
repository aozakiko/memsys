# 专项 01：整库、改期与公开问答

在仓库根目录运行，使用系统测试对应的 Python、NumPy、PyTorch 和 Transformers 环境。先按 [V7](../v7/README.md) 准备 V6 数据和 V7 public 检索输出。前两项可以独立运行。各运行指定新目录或新文件，保留旧记录。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -X utf8 阶段04_实验评测/v10/whole_store.py 阶段04_实验评测/v10/scale_replay
python -X utf8 阶段04_实验评测/v10/boundary.py 阶段04_实验评测/v10/replay.json
python -X utf8 阶段04_实验评测/v10/public_qa.py 阶段04_实验评测/v10/qa_replay --model D:/models/Qwen2.5-0.5B-Instruct
```

将模型位置换成本地目录。输出仅保存在本机。运行时保留 Python 的 assert 检查。

1. 整库：两个子进程依次执行批量导入与重开。默认 10 万条、单用户单会话，每批 500 条，关闭时集中生成检查点。写入时间累计各次 ingest；打开时间包含恢复；重开校验后单独计首次查询，之后取 100 次查询，P99 用线性插值。固定编号作为文本和实体起点，关闭访问回写。记录标识由引擎生成，平分时的顺序和计时可能波动。首轮写入 51.21 秒、关闭 14.55 秒、重开 12.19 秒；预热后首位 99/100，前五 100/100。
2. 改期：按 V9 的版本衔接条件回放 30 个正例，另查 8 个对照中原记录是否仍为第一次实验唯一有效截止日。基线使用 92e9e10 的 course.py 及本轮同一脚本，四组分别通过 12/12、7/12、1/6、4/8。修订后 38 条开发回归用例均通过。
3. 问答：每组按题号哈希抽取 32 题，使用 V7 中 LoCoMo hybrid 和 LongMemEval-S cutoff。空资料与有资料使用相同提示、模型和解码参数。protocol.json 记录版本和题号，answers.json 保存生成，scores.json 逐题评分，summary.json 汇总本地词级 F1 与规范化完全匹配。complete 以裁剪前的标注来源是否齐全划分。LoCoMo 平均 F1 从 0.0419 至 0.2224，完全匹配从 0 至 1；LongMemEval-S 从 0.1588 至 0.2793，完全匹配从 2 至 3。
