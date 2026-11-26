"""Select fixed first failures from the complete saved campus records."""
from pathlib import Path
import hashlib, json

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'results/20261126_205943_campus_bge_550612'


def main():
    summary = json.loads((SOURCE/'summary.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (SOURCE/'raw_queries.jsonl').read_text(encoding='utf-8').split('\n') if line.strip()]
    lines = ['# 校园V2错误分析', '',
        '对象为中文BGE、Qwen真实token预算、测试集192题的完整结果；输入提供结构化三元组。本文只解释保存的证据检索记录，不宣称已完成LLM问答或人工抽取标注。', '',
        f'原始目录：`{SOURCE.relative_to(HERE)}`。原始逐题文件SHA-256：`{hashlib.sha256((SOURCE/"raw_queries.jsonl").read_bytes()).hexdigest()}`。', '',
        '## 按类别查看full配置', '',
        '|类别|题数|有金证据题数|证据召回率|完整证据率|',
        '|---|---:|---:|---:|---:|']
    for category, result in summary['categories']['full'].items():
        def percent(value): return '—' if value is None else f'{100*value:.2f}%'
        lines.append(f'|{category}|{result["queries"]}|{result["answerable"]}|{percent(result["evidence_recall"])}|{percent(result["complete_evidence_rate"])}|')
    lines += ['', '## 固定规则选出的失败样本', '',
        '以下每类取原始文件中第一个full配置、证据未完整命中的样本；未知题取第一个full样本。选择仅用于解释错误，不回写标签、不重调测试参数。', '']
    categories = ['exact_identifier', 'graph_two_hop', 'parallel_facts', 'semantic_paraphrase', 'fixed_budget_sweep', 'unknown_refusal']
    for category in categories:
        row = next(r for r in rows if r['category'] == category and r['variant'] == 'full' and r.get('evidence_recall') != 1)
        lines += [f'### {category}：{row["query_id"]}', '',
            f'问题：{row["question"]}', '',
            '所需事件：`'+', '.join(row['expected_events'])+'`；返回事件：`'+', '.join(row['returned_events'])+'`。', '',
            f'完整JSON包实际预算消耗{row["used_budget"]}/{row["budget"]} token；候选数{row["candidate_count"]}。', '']
        for memory in row['memories'][:2]:
            lines.append('返回例：'+memory['content'])
        lines.append('')
    lines += ['## 可支持的结论与限制', '',
        '- 两跳和并列事实平均只命中一半证据、完整率为0，说明“候选包含部分相关事实”不足以支持需要全部证据的任务；未保存最终候选的全序，不能把所有失败精确归因于某一个阶段。',
        '- 紧预算样本256 token仅保留第一跳，说明包含元数据的真实包成本必须纳入讨论。增大预算不自动解决无关高分内容竞争，需同时看三档固定预算原始结果。',
        '- 标识符、饮食同义改写的失败样本返回了近期居住更新或同主题干扰。现有四因子排序与候选融合仍需开发集调参和实体约束诊断；不能据此宣称真实神经嵌入必然提高全部类型。',
        '- graph_only在本结构化集的完整证据率高于full；这是人工提供实体/三元组条件下的结果。消融未显示full普遍最优，且未做配对显著性检验。',
        '- 36个负例均返回非空记忆包。零约束违反只表示没有返回标签定义的禁用/跨会话证据，不等于系统已正确拒答；下游回答需要支持性核查。',
        '- 上述观察不改变冻结测试集。今后任何排序调整应使用开发集确定，再引入新版本独立测试；当前原始负结果继续保留。', '']
    (HERE/'错误分析_v2.md').write_text('\n'.join(lines), encoding='utf-8')
    print('wrote error analysis')


if __name__ == '__main__':
    main()
