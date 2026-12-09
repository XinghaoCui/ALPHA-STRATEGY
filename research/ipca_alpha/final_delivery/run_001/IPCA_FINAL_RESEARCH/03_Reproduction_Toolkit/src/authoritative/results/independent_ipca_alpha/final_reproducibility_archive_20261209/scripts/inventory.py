from pathlib import Path
from collections import defaultdict
import ast,csv,json,re,shutil,hashlib,os

A=Path(__file__).resolve().parents[1]
R=A.parents[2]
baseline=json.loads((A/'05_frozen_hash_registry.json').read_text(encoding='utf8'))
paths={Path(k):v for k,v in baseline['files'].items()}
by_name=defaultdict(list)
for p in paths: by_name[p.name].append(p)
def rel(p):
    return p.relative_to(R).as_posix() if p.is_relative_to(R) else str(p)
def write(name,data):
    (A/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def csvout(name,rows):
    with (A/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def phase(p):
    m=re.search(r'phase[_]?([0-9]+(?:_[1-6])?)',rel(p),re.I)
    return m.group(1).replace('_','.') if m else p.parent.name
links=[]
inputs=defaultdict(set)
outputs=defaultdict(set)
def evidence(doc,role,raw,digest):
    if not isinstance(raw,str) or not isinstance(digest,str) or not re.fullmatch('[a-fA-F0-9]{64}',digest): return
    q=Path(raw)
    direct=[q] if q.is_absolute() else [doc.parent/q,R/q]
    exact=[p for p in direct if p in paths]
    candidates=exact or by_name.get(q.name,[])
    matching=[p for p in candidates if paths[p].get('sha256')==digest.lower()]
    match=matching[0] if len(matching)==1 else (exact[0] if len(exact)==1 else None)
    status=('verified' if match in matching else 'hash_mismatch' if match else 'ambiguous' if candidates else 'unverified')
    links.append(dict(manifest=rel(doc),role=role,recorded_path=raw,resolved_path=rel(match) if match else '',sha256=digest,status=status))
    if status=='verified':
        table=outputs if re.search('output|files|result|artifact',role,re.I) and not re.search('input|protect|code|script|source',role,re.I) else inputs
        table[match].add(rel(doc))
def walk(doc,value,role=''):
    if isinstance(value,dict):
        for key in ('path','relative_path','file','absolute_path'):
            if key in value:
                evidence(doc,role,value[key],value.get('sha256',value.get('file_sha256')))
                break
        for k,v in value.items():
            if isinstance(v,str) and ('.' in k or '/' in k or '\\' in k):
                evidence(doc,role,k,v)
            elif isinstance(v,(dict,list)):
                walk(doc,v,f'{role}/{k}')
    elif isinstance(value,list):
        for v in value: walk(doc,v,role)
json_errors=[]
for p in paths:
    if p.suffix=='.json' and re.search('manifest|hash|registry|protect',p.name,re.I):
        try: walk(p,json.loads(p.read_text(encoding='utf-8-sig')))
        except (OSError,UnicodeError,json.JSONDecodeError) as e: json_errors.append((rel(p),str(e)))
    elif p.suffix.lower()=='.txt' and re.search('sha256|checksums',p.name,re.I):
        for line in p.read_text(encoding='utf-8-sig',errors='replace').splitlines():
            m=re.match(r'^([a-fA-F0-9]{64})\s+\*?(.+)$',line)
            if m:evidence(p,'checksums',m[2],m[1])
inventory=[]; code=[]; funcs=[]; snapshot=[]
for p,fp in paths.items():
    loc=rel(p)
    scoped=loc.startswith('research/') and p.suffix=='.py'
    proof=sorted(inputs[p]|outputs[p])
    usage='provenance reference' if proof else 'unverified'
    purpose='historical artifact' if loc.startswith('results/') else 'source or supporting data'
    if scoped:
        src=p.read_text(encoding='utf-8-sig')
        try:
            tree=ast.parse(src,filename=loc)
            doc=ast.get_docstring(tree)
            purpose=doc.splitlines()[0] if doc else 'See function index and execution evidence'
            imports=[]; calls=[]; cli=[]
            for node in ast.walk(tree):
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    imports.append(ast.unparse(node))
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    funcs.append(dict(path=loc,function=node.name,start=node.lineno,end=node.end_lineno,signature=ast.unparse(node.args),docstring=ast.get_docstring(node) or '',calls=' | '.join(sorted({ast.unparse(c.func) for c in ast.walk(node) if isinstance(c,ast.Call)}))))
                if isinstance(node,ast.Call):
                    name=ast.unparse(node.func)
                    if name.endswith('.add_argument'): cli.append(ast.unparse(node))
                    if re.search(r'write_|to_csv|to_parquet|to_json|mkdir|save|replace|unlink|connect|requests|urlopen|subprocess|open$',name): calls.append(f'{node.lineno}:{name}')
            syntax='PASS'
        except SyntaxError as e:
            syntax=str(e); imports=[]; calls=[]; cli=[]
        named=[q for q in proof if re.search('reproducibility|input_hashes|frozen_inputs',q,re.I)]
        usage='pinned by historical run manifest' if named else 'execution unverified'
        deps=sorted({d['resolved_path'] for d in links if d['manifest'] in named and d['status']=='verified' and d['resolved_path']!=loc and not re.search('output|/files',d['role'])})
        products=sorted({d['resolved_path'] for d in links if d['manifest'] in named and d['status']=='verified' and re.search('output|/files',d['role'])})
        code.append(dict(path=loc,research_phase=phase(p),actual_usage=usage,evidence=' | '.join(named),syntax=syntax,imports=' | '.join(sorted(set(imports))),cli=' | '.join(cli),side_effect_sites=' | '.join(calls),input_dependencies=' | '.join(deps),output_dependencies=' | '.join(products)))
        proof=deps; product=products
    else: product=sorted(outputs[p])
    if scoped or (p.suffix=='.py' and p.is_relative_to(R) and (inputs[p] or p.name in ('data_loader.py','characteristics.py','factors.py','factor_eval.py','holdings_ledger.py','cost_model.py'))):
        dest=A/'source_snapshot'/loc
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dest)
        snapshot.append(dict(path=loc,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),baseline=fp.get('sha256'),phase=phase(p),actual_usage=usage))
    inventory.append(dict(relative_path=loc,file_type=p.suffix.lstrip('.'),research_phase=phase(p),purpose=purpose,actual_usage=usage,input_dependencies=' | '.join(proof),output_dependencies=' | '.join(product),sha256=fp.get('sha256'),status='verified' if usage=='pinned by historical run manifest' else 'historical' if loc.startswith('results/') else 'unverified',bytes=fp.get('bytes')))
csvout('01_project_inventory.csv',inventory)
csvout('03_code_execution_map.csv',code)
csvout('04_result_source_crosswalk.csv',links)
csvout('CODE_FUNCTION_INDEX.csv',funcs)
write('source_manifest.json',snapshot)
write('result_manifest.json',{rel(p):v for p,v in paths.items() if rel(p).startswith('results/')})
write('logs/inventory_checks.json',dict(json_errors=json_errors,asset_count=len(paths),sources=len(code),evidence_rows=len(links),statuses={s:sum(x['status']==s for x in links) for s in {x['status'] for x in links}},syntax_errors=[x['path'] for x in code if x['syntax']!='PASS']))
print(len(paths),len(code),len(links))

