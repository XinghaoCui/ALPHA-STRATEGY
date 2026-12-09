import sys, zipfile
from pathlib import Path
for f in Path(sys.argv[1]).rglob("*.body"):
    if f.stat().st_size<50000:continue
    try:
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if n.find(".dist-info/METADATA")>0 and n.lower().startswith(("reportlab-","charset_normalizer-","markdown_it_py-","weasyprint-")):
                    print(n,f)
    except (OSError,zipfile.BadZipFile): pass
