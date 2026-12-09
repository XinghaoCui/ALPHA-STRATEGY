import ast,re,sys
from pathlib import Path
for p in Path(sys.argv[1]).rglob("*.py"):
    s=p.read_text(encoding="utf-8-sig")
    for n in ast.walk(ast.parse(s)):
        if isinstance(n,ast.keyword) and n.arg and ("password" in n.arg or "api_key" in n.arg):
            v=n.value
            print(p.name,n.lineno,n.arg,type(v).__name__,(len(str(v.value)) if isinstance(v,ast.Constant) else None))
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and re.search(r"(postgresql\+[^:]*://|postgresql://).+:.+@", n.value):
            print("HARD_CODED_URI",p.name,n.lineno)
