from pathlib import Path
import ast, csv, importlib.machinery, json, sys
archive=Path(__file__).resolve().parents[1]
root=archive.parents[2]
inventory=list(csv.DictReader((archive/'03_code_execution_map.csv').open(encoding='utf-8-sig')))
folders=[str(p) for p in sorted({(root/x['path']).parent for x in inventory})]
rows=[]
for row in inventory:
    p=root/row['path']
    tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    replay_path=[str(root/"results/fiveleg_improvement_20261201")] if row["path"].endswith("phase6_2_replay/replay.py") else []
    search=[str(p.parent),str(root),*replay_path,*folders,*sys.path]
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):
            imports=[x.name for x in n.names]
        elif isinstance(n,ast.ImportFrom):
            imports=[n.module] if n.module and n.level==0 else []
        else:
            continue
        for module in imports:
            head=module.split('.')[0]
            st=(importlib.machinery.BuiltinImporter.find_spec(head)
                or importlib.machinery.FrozenImporter.find_spec(head)
                or importlib.machinery.PathFinder.find_spec(head,search))
            rows.append(dict(path=row['path'],line=n.lineno,module=module,status='PASS_RESOLVE_TOP_LEVEL' if st else 'UNVERIFIED',origin=str(st.origin) if st else ''))
with (archive/'logs/import_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),sum(x['status']=='UNVERIFIED' for x in rows))

