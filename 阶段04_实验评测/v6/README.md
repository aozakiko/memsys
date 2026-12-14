# 第 11 周｜数据集与标注规范 V6

本轮固定三套输入。校园集通过自然语言写入接口回放，LongMemEval 以会话为证据单元，LoCoMo 以对话轮次为证据单元。三套数据分别计分。

| 数据来源 | 样本和分组 | 标签与回放约定 |
|---|---|---|
| 校园学习助手 | 36 组、72 个会话、252 条记录、288 题。开发 12 组 96 题，测试 24 组 192 题 | 固定合成样本，按用户和课程改期措辞族划分。题型为指代、更新前读取、未知信息、改期、历史、干扰、会话隔离、私有读取，各 36 题。 |
| [LongMemEval-S cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f) | 全量 500 题，23,867 个会话实例 | 逐题建库。按会话日期稳定排序，等时保持原序。主条件取提问时刻及以前的会话，对照条件使用完整历史。原题号后缀 `_abs` 标记拒答，参考会话可用于解释拒答。 |
| [LoCoMo10 作者版](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376) | 10 组对话、272 个有记录的会话、5,882 轮、1,986 题 | 保持原会话顺序和轮次，问答使用整组对话。类别 5 的 446 题独立评估，保留原始答案、干扰答案和证据。 |

数据来源：LongMemEval 使用作者 cleaned 仓库的 `longmemeval_s_cleaned.json`，元数据标注 MIT。LoCoMo 使用 Maharana 等人 ACL 2024 配套仓库的 `data/locomo10.json`，作者仓库提供 CC BY-NC 4.0 许可。本轮转换内容为原始文字、人物与会话时间，参考答案和来源编号单独保存。代码运行环境为 Python 3.11+。

## 复现与核对

从仓库根目录执行。每次构建使用新目录。完整构建以固定的源文件 SHA-256 校验两个作者版本。

```powershell
python -X utf8 阶段04_实验评测/v6/freeze.py build release-v6 --long-source path/to/longmemeval_s_cleaned.json --loco-source path/to/locomo10.json
python -X utf8 阶段04_实验评测/v6/freeze.py verify release-v6
python -X utf8 阶段04_实验评测/v6/check_dev.py release-v6 dev_replay.jsonl
python -X utf8 -m pytest -q 阶段04_实验评测/v6/test_freeze.py
```

仅复现校园集时用 `python -X utf8 阶段04_实验评测/v6/freeze.py build campus-v6 --campus-only`。安装 openpyxl 后可运行 `python -X utf8 阶段04_实验评测/v6/review_sheet.py campus-v6 review.xlsx` 生成空白复核表。完整数据的清单哈希为 `c2f16b47c4654da7e888d0656b269b33e88088881080723a0a54a4198880be6b`。

## 事件、可见范围与评分

- 每个数据目录含 `input.jsonl`、`labels.private.jsonl`、`review.jsonl`。输入记录的事件 ID 在所属组内唯一，问题 ID 关联独立评分记录。JSONL 以换行符 LF 为界。作者日期统一以 UTC 记排序，校园时间带东八区偏移。
- 问题的 `after` 表示已写入的事件数。校园回放逐条写入前缀，以当前提问会话读取。公开基准的会话属于同题或同组共享历史。LongMemEval 同名会话按出现位置生成独立 ID，重复引用的支持会话须能唯一定位。跨会话授权和去重后的来源映射分别核验。
- 校园标签中，`evidence` 为回答所需事件，`forbidden` 为该题排除的历史版本、干扰或私有记录。指代问题同时记录对象与指代语句。历史题以原日期为准，改期题以新日期为准。无依据和跨会话私有题用 `abstain=true` 标记。答案日期标准化为 YYYY-MM-DD，课程和教室保留精确标识。
- 召回率按各题命中证据数除以目标证据数计算，完整证据率按全部目标均命中的题数计算。另列排除项混入率、私有记录越界数以及拒答题空包率。答案正确率由问答阶段的模型输出计算。
- LoCoMo 分隔符、冒号、数字前导零和重复引用按确定规则规范化。缺失或无法定位的引用进入复核清单，保留原题参与问答，逐轮证据评分使用完整可定位的题目并报告分母。LongMemEval 同时报告截止时点和完整历史条件，统计跨截止时刻的支持会话。
- 校园样本由固定模板和规则标注。复核者独立填写可答性、答案、证据和干扰编号，逐题记录差异。每次修改样本或标注都生成新版本及对应清单。
