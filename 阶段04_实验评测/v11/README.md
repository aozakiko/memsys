# 专项 02：检索范围、混合读写和下游回答

在仓库根目录运行，沿用 [V10](../v10/README.md) 的环境、原始目录与模型。各次运行指定全新的输出目录。在同一台机器上依次运行生成、基线、修订版。保留 Python assert 检查。

## 配对问答

需要 V6 冻结输入及标注、V7 public 检索结果、V10 的 qa/protocol.json 与 qa/answers.json。将路径换成本地模型位置。

```powershell
python -X utf8 阶段04_实验评测/v11/paired_qa.py 阶段04_实验评测/v11/qa_replay --model D:/models/Qwen2.5-0.5B-Instruct
```

- retrieved：沿用 V10 原始检索和生成输出。short：替换系统指令，要求简短、列举时用逗号、按最近适用更新回答，逐题校验其余提示与原组相同。
- support：原始指令，换用提问时点已可见的标注来源，继续按 V10 规则选取 96 词元窗口。模型输入只含来源摘录与提问，标注答案用于生成后计分。该组用于诊断，来源条数也随标注变化。
- 分组以 summary.json 为准；visible 后缀表示标注来源在提问时全部可见。answers.json 是原始输入输出，scores.json 是逐题评分，protocol.json 含模型、基线和脚本校验值。EM 为规范化后的整句完全匹配，F1 按多重词集重合数逐题计算再取算术平均。

## 同一检查点的两个引擎版本

需要 V10 whole_store.py 默认运行产生的 v10/scale100k/db/checkpoint.json 和同批 before.json。用 git worktree 把旧版源码放入新的本地路径，环境变量 MEMSYS_SOURCE 指定 Python 代码目录。基线只执行读取；新版接着执行交替读写。程序用临时副本运行并在结束后清理副本。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
git worktree add --detach ../memsys-v10 d093ba8
$env:MEMSYS_SOURCE = (Resolve-Path '../memsys-v10/阶段03_系统实现').Path
python -X utf8 阶段04_实验评测/v11/mixed.py 阶段04_实验评测/v11/base_replay
Remove-Item Env:MEMSYS_SOURCE
python -X utf8 阶段04_实验评测/v11/mixed.py 阶段04_实验评测/v11/revised_replay --mixed --baseline 阶段04_实验评测/v11/base_replay
```

1. config.json 记录源码及检查点 SHA-256。两组各执行一次冷查询、100 次预热后查询，逐题比较完整记忆包、候选数量、提交号和预算使用量。comparison.json 只在全部配对通过时生成。P99 用线性插值计算。
2. 新版另运行 130 次启用访问回写的查询，每次取前五条；第 32、96 次前各写入一条教室更正。每 64 次提交触发一次同步检查点。混合回放按顺序执行，单独计量更正写入和每次查询，关闭后重开比对全部记录。
3. 记录来自单会话，查询含实验室编号，输入向量采用哈希特征。时间索引的完整范围判断只在所有记录均可见时复用快照；其他情况按分区与时效筛选。
