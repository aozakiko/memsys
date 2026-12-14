from __future__ import annotations
import argparse
import json
from pathlib import Path

from .store import MemoryStore


def main(argv=None):
    parser=argparse.ArgumentParser(description="Local inspectable long-term memory prototype")
    parser.add_argument("--data",default="memory_data",help="Persistent storage directory")
    parser.add_argument("--embedding",choices=["hash","local","transformers"],default="hash")
    parser.add_argument("--embedding-model",default="bge-m3")
    parser.add_argument("--embedding-path",help="Existing local safetensors embedding folder")
    parser.add_argument("--tokenizer-path",help="Existing answering-model tokenizer folder")
    parser.add_argument("--generator-path",help="Existing local causal safetensors model folder")
    parser.add_argument("--model-extraction",action="store_true",help="Use the explicit local generator for extraction")
    parser.add_argument("--lexical-backend",choices=["bm25","overlap"],default="bm25")
    parser.add_argument("--ann-backend",choices=["lsh","hnsw"],default="lsh")
    parser.add_argument("--hnsw-m",type=int,default=16)
    parser.add_argument("--ef-construction",type=int,default=100)
    parser.add_argument("--ef-search",type=int,default=64)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ["write","query","answer","list","timeline","maintain","demo"]:
        p=sub.add_parser(name)
        p.add_argument("--user",default="demo-student")
        p.add_argument("--session",default="study-01")
        if name in {"write","query","answer"}:p.add_argument("text")
        if name=="write":
            p.add_argument("--shared",action="store_true")
            p.add_argument("--event-time",help="Explicit event time in ISO 8601, independent of validity")
        if name in {"query","answer"}:
            p.add_argument("--budget",type=int,default=4000)
            p.add_argument("--as-of")
        if name=="maintain":
            p.add_argument("--max-active",type=int,default=10)
            p.add_argument("--consolidate",action="store_true")
            p.add_argument("--summary-min",type=int,default=3)
            p.add_argument("--summary-max-chars",type=int,default=400)
            p.add_argument("--summary-trigger-tokens",type=int)
    sub.add_parser("stats")
    p=sub.add_parser("serve");p.add_argument("--port",type=int,default=8765)
    p.add_argument("--open-browser",action="store_true",help="Open the local walkthrough on startup")
    args=parser.parse_args(argv)
    options=dict(vector_backend=args.embedding,embedding_model=args.embedding_model,
                 embedding_model_path=args.embedding_path,lexical_backend=args.lexical_backend,
                 ann_backend=args.ann_backend,hnsw_m=args.hnsw_m,
                 ef_construction=args.ef_construction,ef_search=args.ef_search)
    if args.tokenizer_path:
        from .tokenization import HuggingFaceTokenizer
        options['default_tokenizer']=HuggingFaceTokenizer(args.tokenizer_path)
    qa=None
    if args.command=='answer' or args.model_extraction or args.generator_path and args.command=='serve':
        if not args.generator_path:parser.error('--generator-path is required for answer/model extraction')
        from .generation import TransformersGenerator,EvidenceQA,TransformersExtractor
        generator=TransformersGenerator(args.generator_path)
        qa=EvidenceQA(generator)
        options.setdefault('default_tokenizer',generator.budget_tokenizer)
        if args.model_extraction:options['extractor']=TransformersExtractor(generator)
    if args.command=="serve":
        from .web import serve
        serve(args.data,port=args.port,qa=qa,open_browser=args.open_browser,**options)
        return
    with MemoryStore(args.data,**options) as store:
        if args.command=="write":
            write_options = {"shared": args.shared}
            if args.event_time is not None:
                write_options["event_time"] = args.event_time
            result=store.ingest(args.user,args.session,args.text,**write_options)
        elif args.command=="query":
            result=store.query(args.user,args.session,args.text,token_budget=args.budget,as_of=args.as_of)
        elif args.command=="answer":
            result=qa.answer(store,args.user,args.session,args.text,memory_budget=args.budget,as_of=args.as_of)
        elif args.command=="list":result=store.list_memories(args.user,args.session)
        elif args.command=="timeline":result=store.timeline(args.user,args.session)
        elif args.command=="maintain":
            result=store.maintain(args.user,args.session,max_active=args.max_active,consolidate=args.consolidate,
                                  summary_min=args.summary_min,summary_max_chars=args.summary_max_chars,
                                  summary_trigger_tokens=args.summary_trigger_tokens)
        elif args.command=="stats":result=store.stats()
        elif args.command=="demo":result=seed_demo(store,args.user,args.session)
        print(json.dumps(result,ensure_ascii=False,indent=2))


def seed_demo(store,user="demo-student",session="study-01"):
    results=[]
    results.append(store.write(user,session,"我住在武汉",subject=user,predicate="居住城市",object="武汉",
                               valid_from="2026-01-01",importance=.7))
    results.append(store.write(user,session,"现在我住在上海",subject=user,predicate="居住城市",object="上海",
                               valid_from="2026-11-01",correction=True,importance=.7))
    results.append(store.write(user,session,"数据结构课程由王老师授课",subject="数据结构",predicate="任课教师",
                               object="王老师",valid_from="2026-09-01"))
    results.append(store.write(user,session,"王老师在A302办公室",subject="王老师",predicate="办公室",
                               object="A302",valid_from="2026-09-01"))
    results.append(store.write(user,session,"我对花生过敏，请始终保留",subject=user,predicate="过敏史",object="花生",
                               valid_from="2026-01-01",permanent=True,protected=True,importance=1.0))
    return {"written":results,"historical_query":store.query(user,session,"居住城市",as_of="2026-06-01",
                token_budget=5000,record_access=False),"two_hop_query":store.query(user,session,"数据结构老师办公室",
                entity="数据结构",hops=2,token_budget=5000,record_access=False)}


if __name__=="__main__":main()
