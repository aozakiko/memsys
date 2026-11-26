"""Build a report from actual completed v2 runs, never expected scores."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,statistics

HERE=Path(__file__).resolve().parent

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def hash_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fmt(value,percent=False):
 if value is None:return '—'
 return f'{value*100:.2f}%' if percent else f'{value:.3f}'

def choose():
 found={}
 for path in sorted((HERE/'results').glob('*/summary.json')):
  result=load(path)
  if not (path.parent/'environment.json').exists():continue # bounded probes are not final experiments
  audit_path=path.parent/'dependency_audit.json'
  audited=load(audit_path) if audit_path.exists() else {}
  exact=result.get('status')=='completed' and not result.get('source_changed')
  independently_eligible=audited.get('eligible_for_retrieval_analysis') and audited.get('original_summary_sha256')==hash_file(path)
  if not (exact or independently_eligible):continue
  env=load(path.parent/'environment.json');args=env['arguments'];command=args['command']
  if command=='campus' and args['split']=='test' and not args['limit_groups']:
   key='campus_'+args['backend']+('_model_tokens' if args.get('tokenizer_path') else '_bytes')
  elif command=='public' and not args['limit_groups']:
   key='public_'+args['condition']+'_'+args.get('visibility','question_date_cutoff')+'_'+args['backend']
  elif command=='scale':key='scale_'+args['backend']
  elif command=='query_revalidation':key='query_only_revalidation_'+args['backend']
  else:continue
  found[key]=(path,result,env)
 return found

def main():
 found=choose();index=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),scope='Second-round technical experiments; no academic approval or official full benchmark QA',experiments={})
 for key,(path,res,env) in found.items():
  audit_path=path.parent/'dependency_audit.json'
  index['experiments'][key]=dict(path=str(path.parent.relative_to(HERE)),summary_sha256=hash_file(path),runner_sha256=res['runner_sha256'],source_hashes=res['source_before'],arguments=env['arguments'],
    raw_status=res['status'],dependency_audit=load(audit_path) if audit_path.exists() else None,
    runner_file=('run_query_revalidation_v2.py' if env['arguments']['command']=='query_revalidation' else ('run_scale_final.py' if env['arguments']['command']=='scale' else ('run_public_full_history_v2.py' if env['arguments'].get('visibility')=='full_haystack' else 'run_v2.py'))),
    helper_runner_sha256=res.get('helper_runner_sha256'),
    protocol_audit_sha256=hash_file(path.parent/'protocol_audit.json') if (path.parent/'protocol_audit.json').exists() else None)
 index['data_manifest_sha256']=hash_file(HERE/'data/manifest.json')
 index['pending']=['Official full-set generated-answer scoring and calibrated evaluator','Independently human-reviewed campus natural-language extraction set','100000-row and long-duration physical storage growth','Semantic summary faithfulness and downstream QA comparison','Defined hardware/load and supervisor-confirmed latency target']
 (HERE/'结果索引_v2.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
 lines=['# 第二轮实验报告：真实嵌入、困难检索与规模验证','',
  '生成日期：2026-11-26。正文汇总实际运行：优先采用 `completed` 且首尾源码相同的记录；如果运行期间仅未调用的抽取/生成模块发生补丁，则保留原provisional状态，另用依赖核验侧车明确说明检索模块未变。旧轮、原状态与失败记录均不覆盖；开发烟测和下载失败不计作成功实验。',
  '', '## 1. 协议、版本与范围','',
  '- 每轮保存环境、参数、源码快照、源码哈希、runner哈希和逐题记录；入口为本目录“结果索引_v2.json”。不同轮次的路径和分数不拼装成一次全量运行。',
  '- 校园V2在升级系统跑分前冻结：18组、1962主事件、18异用户同名记录、288题。开发6组96题，测试12组192题。每组96条随机干扰；输入/公共问题/私有标签物理分离。',
  '- 校园输入仍提供显式三元组和时间；这不是自由文本抽取准确率，也不是独立人工标注或LLM回答正确率。私有标签在全部write/query完成后才加载计分。',
  '- 神经模型使用本地固定版本BGE，小包预算使用Qwen2.5-0.5B-Instruct匹配的真实tokenizer；若某行使用字节代理，则明确另列，不能当同token预算比较。',
  '- 校园预算预设为256/512/768/1024真实token，与原始标称1200/2400/3600/4800字节的固定映射写在跑分前的runner中；没有根据测试结果调整金标签或挑选最好预算。',
  '- 路由消融保留相同四因子最终排序与MMR，只开关候选通路。`lexical_only`是“BM25候选单路后仍用四因子重排”，不是纯BM25最终排名；`vector_only`也不是去掉所有其他排序因素的纯余弦基线。',
  '- 全部文档/模型调用均在本机；下载仅获取公开模型和公开作者数据，没有上传本地课题材料。','',
  '## 2. 困难校园测试集结果','',
  '证据召回率是每题所需来源事件的召回比例；完整证据率要求该题所有所需事件均召回。负例空包率独立列出，只是检索诊断，不冒充模型拒答准确率。','',
  '|后端/预算|候选配置|测试题|可回答题|证据召回率|完整证据率|约束违反次数|负例空包率|',
  '|---|---|---:|---:|---:|---:|---:|---:|']
 campus=[]
 for key,(path,result,env) in found.items():
  if not key.startswith('campus_'):continue
  budget='model tokens' if env['arguments'].get('tokenizer_path') else 'UTF-8 bytes'
  for variant,m in result['results'].items():
   lines.append(f'|{env["arguments"]["backend"]}/{budget}|{variant}|{m["queries"]}|{m["answerable"]}|{fmt(m["evidence_recall"],True)}|{fmt(m["complete_evidence_rate"],True)}|{m["constraint_violations"]}|{fmt(m["empty_package_rate_on_negative"],True)}|')
   campus.append((key,variant,m))
 lines+=['','解释时应同时查看逐类别结果。高证据召回不保证回答模型利用证据；图候选不保证最终排序保留完整路径；负例仍返回无关记忆说明需要下游支持性检查/拒答，而不是把所有返回内容都当答案。未进行配对显著性检验，不能仅凭少数百分点差异宣称普遍优越。','',
  '## 3. 作者公开数据与支持会话检索','',
  'LongMemEval-cleaned作者库固定revision为 `98d7416c24c778c2fee6e6f3006e7a073259d48f`，数据卡声明MIT。通过hf-mirror运输，下载文件按作者库Git-LFS SHA-256核验。原版已由作者标为deprecated；cleaned版不能与原论文原版成绩直接混比。获取记录在 `public_sources/longmemeval-cleaned`。','',
  '按 `SHA256(question_id)` 升序预固定20题，不因难易或运行结果择优；会话完整文本分成1600字符块、无重叠。原始 `answer_*` 会话ID改不透明哈希，turn内 `has_answer` 和答案/支持会话标注均不进入write/query。公开检索用英文BGE与显式英文检索前缀；校园用中文BGE。','',
  '**支持会话召回只是代理指标：返回支持会话的任一块，不证明该块含精确答案，更不等于LLM问答已答对。oracle条件只含关键会话，必须与完整haystack的s_cleaned分开。**','',
  '原始20题中4题含晚于提问时间的会话，共818/6639块；其中3题的5/40个支持会话也晚于提问时间。`question_date_cutoff`保留按提问时间可见的诊断，12.5%的支持会话在该条件不可达；即使检索完美，其宏平均支持会话召回上限也仅88.33%、全部支持会话率上限85%。`full_haystack`在同一固定库的副本上仅将as_of改为max(提问时间,会话时间)，now仍为提问时间，不改来源日期或金标签；20/20副本查询前后持久文件逐字节一致。两条件并列，均非官方QA评分。协议核验见 `public_prepared/s_cleaned/protocol_audit.json`。','',
  'cutoff原始summary中的model_language_note误用了此前写死的中文模型说明；原记录不覆盖，结果目录的protocol_audit.json按实际environment参数与raw.embedding_backend纠正为英文BGE固定版本。该文案不参与检索计算。','',
  '|公开条件/可见性|后端|候选配置|题数|支持会话召回|全部支持会话率|平均查询ms|',
  '|---|---|---|---:|---:|---:|---:|']
 public=[]
 for key,(path,result,env) in found.items():
  if not key.startswith('public_'):continue
  for variant,m in result['results'].items():
   visibility=env['arguments'].get('visibility','question_date_cutoff')
   lines.append(f'|{env["arguments"]["condition"]}/{visibility}|{env["arguments"]["backend"]}|{variant}|{m["questions"]}|{fmt(m["support_session_recall"],True)}|{fmt(m["all_support_sessions_rate"],True)}|{fmt(m["mean_query_ms"])}|')
   public.append((key,variant,m))
 if not public:lines.append('|尚无已完成记录|—|—|0|—|—|—|')
 lines+=['','正式原论文QA评分、模型评审一致性和全500题评价尚未完成。任何真实Qwen小样本链路验证须另列题量、提示词、生成参数、原始回答和评分方法，不能代替此处没有运行的正式全量实验。路由质量试验固定先跑full再其他配置，冷索引/查询缓存开销会归入首项，故其平均耗时不可直接解释为公平的路由速度排名；规模试验另行分离冷启动和预热查询。','',
  '## 4. 实际规模与空间','',
  '逐条write保留WAL与段文件持久确认；没有用批量导入替代单次ACK。规模负载使用hash向量与BM25，不包含神经文档编码成本。周期检查点为1000，旧轮为64，不能据此将新旧耗时差异全部归因于算法。每次单列新库的索引建立/首查询，再做5次预热、100次计时查询；六轮在同一进程顺序运行，首查询不是每次独立进程的冷启动。P99基于100个样本，不是高并发服务尾延迟保证。主代理在规模窗口暂停神经推理，但文件编辑/下载等后台任务可能继续，不是独占硬件服务等级验收。','',
  '|记录数|重复|计时查询数|检查点间隔|写入秒|写入条/秒|索引建立/首查询ms|预热后均值ms|预热后P99ms|检查点后总字节|',
  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 scale=[]
 for key,(path,result,env) in found.items():
  if not key.startswith('scale_'):continue
  for r in result['results']:
   total=r['bytes_after_checkpoint'].get('total',0)
   lines.append(f'|{r["n"]}|{r["repeat"]}|{r["queries"]}|{r["checkpoint_every"]}|{fmt(r["write_seconds"])}|{fmt(r["writes_per_second"])}|{fmt(r.get("index_build_and_cold_query_ms"))}|{fmt(r["mean_query_ms"])}|{fmt(r["p99_query_ms"])}|{total}|')
   scale.append(r)
 if not scale:lines.append('|尚无已完成记录|—|—|—|—|—|—|—|—|—|')
 lines+=['','规模原始记录另存每轮exact_fallbacks，LSH候选不足时的精确回退必须保留；本规模负载只测性能，未测万条规模的近似召回率，也不证明查询复杂度已达次线性。1万条完成不等于10万条已完成。空间统计覆盖该存储目录的段文件、WAL、检查点和归档，不含模型权重或实验副本，不把活跃条目减少视作总磁盘恒定。','']
 for key,(path,result,env) in found.items():
  if not key.startswith('query_only_revalidation_'):continue
  group=result['results'];large=[r for r in group if r['n']==10000]
  samples=[json.loads(x) for x in (path.parent/'latency_samples.jsonl').read_text(encoding='utf-8').split('\n') if x.strip()]
  lines+=['补充可复核性检查：原写入实验仅保存六轮延迟汇总，未保存逐点值，故不能事后从原样本重算其P99。独立query-only复核复制原六库，未重做事件写入；每库5次预热、100次计时，共保存600个latency_ms、查询key和ANN回退。原库与副本在record_access=False前后文件哈希均相同，首尾源码一致；root暂停神经推理，后台工作站负载仍不完全受控。该补充10k三轮查询均值范围为'+fmt(min(r['mean_query_ms'] for r in large))+'—'+fmt(max(r['mean_query_ms'] for r in large))+'ms，P99范围为'+fmt(min(r['p99_query_ms'] for r in large))+'—'+fmt(max(r['p99_query_ms'] for r in large))+'ms；600点中'+str(sum(p['latency_ms']>1000 for p in samples))+'点超过1秒，最大值'+fmt(max(p['latency_ms'] for p in samples))+'ms，长尾原因尚未定位，不能将该工作站结果当作稳定的服务延迟保证。逐点文件与六轮汇总位于 `'+str(path.parent.relative_to(HERE))+'`。这是另一次只读查询复核，不能替换上表原写入实验的P99。索引第六项 `'+key+'` 可定位；`结果一致性核验.json`从600个保存值独立重算均值和P50/P95/P99。','']
 lines+=[
  '## 5. 后续仍需完成','',
  '1. 正式全量公开QA、明确的回答/评分模型与成本，保留拒答题和错误答案，不只报告有利子集。',
  '2. 人工复核的自然语言抽取标注，复杂指代/相对时间/否定及独立标注一致性。',
  '3. 10万条、长期回放、多分区/并发、摘要前后质量—总空间曲线及真正语义摘要忠实性。',
  '4. 根据真实结果写论文讨论，明确已有算法、系统实现与本课题集成贡献，不预填导师评阅/查重/答辩结论。','']
 # Exact raw values drive plots; every chart includes zero.
 try:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  figs=HERE/'figures';figs.mkdir(exist_ok=True)
  if campus:
   routes=list(dict.fromkeys(v for key,v,m in campus));backends=list(dict.fromkeys(key for key,v,m in campus))
   fig,ax=plt.subplots(figsize=(10.2,4.7));width=.8/max(1,len(backends));colors=['#2a7f9e','#c47d36']
   for index,backend in enumerate(backends):
    values={v:m['complete_evidence_rate']*100 for key,v,m in campus if key==backend}
    ax.bar([i+(index-(len(backends)-1)/2)*width for i in range(len(routes))],[values.get(v,0) for v in routes],width=width,label=backend,color=colors[index%len(colors)])
   ax.set_xticks(range(len(routes)),routes,rotation=12);ax.set_ylim(0,100);ax.set_ylabel('Complete evidence (%)');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(figs/'campus_route_complete_evidence.png',dpi=180);plt.close(fig)
   lines+=['## 6. 由原始结果绘图','','![校园各候选配置完整证据率](figures/campus_route_complete_evidence.png)','']
  if public:
   routes=list(dict.fromkeys(v for key,v,m in public));conditions=list(dict.fromkeys(key for key,v,m in public))
   fig,ax=plt.subplots(figsize=(10.2,4.7));width=.8/max(1,len(conditions));colors=['#2a7f9e','#c47d36']
   for index,condition in enumerate(conditions):
    values={v:m['support_session_recall']*100 for key,v,m in public if key==condition}
    ax.bar([i+(index-(len(conditions)-1)/2)*width for i in range(len(routes))],[values.get(v,0) for v in routes],width=width,label=condition,color=colors[index%len(colors)])
   ax.set_xticks(range(len(routes)),routes);ax.set_ylim(0,100);ax.set_ylabel('Support-session recall (%), fixed n=20');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(figs/'public_session_recall.png',dpi=180);plt.close(fig)
   lines+=['![固定20题支持会话召回代理](figures/public_session_recall.png)','']
  if scale:
   sizes=sorted({r['n'] for r in scale});means=[statistics.mean(r['mean_query_ms'] for r in scale if r['n']==n) for n in sizes]
   lows=[means[i]-min(r['mean_query_ms'] for r in scale if r['n']==n) for i,n in enumerate(sizes)]
   highs=[max(r['mean_query_ms'] for r in scale if r['n']==n)-means[i] for i,n in enumerate(sizes)]
   fig,ax=plt.subplots(figsize=(7.5,4.1));ax.errorbar(sizes,means,yerr=[lows,highs],marker='o',capsize=5,color='#2a7f9e',label='Mean of 3 runs; whiskers min/max');ax.set_xticks(sizes);ax.set_ylim(bottom=0);ax.set_xlabel('Actual stored records');ax.set_ylabel('Warm mean query latency (ms)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(figs/'scale_latency.png',dpi=180);plt.close(fig)
   lines+=['![实际规模平均查询延迟](figures/scale_latency.png)','']
 except Exception as exc:lines+=['绘图未完成：'+repr(exc)+'。表格与原始JSON仍为证据。','']
 (HERE/'实验阶段报告_v2.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps({'indexed':list(found),'report':str(HERE/'实验阶段报告_v2.md')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
