import email
from pathlib import Path
import shutil
import sys
import zipfile

cache,wheels=map(Path,sys.argv[1:3])
wheels.mkdir(exist_ok=True)
wanted={tuple(s.strip().lower().split("==")) for s in Path(sys.argv[3]).read_text().splitlines() if "==" in s}
for p in cache.rglob("*"):
    if p.suffix not in {".body",".whl"} or p.stat().st_size<1000:
        continue
    try:
        with zipfile.ZipFile(p) as f:
            names=f.namelist()
            m=[n for n in names if n.endswith(".dist-info/METADATA")]
            if len(m)!=1:
                continue
            meta=email.message_from_bytes(f.read(m[0]))
            k=(meta["Name"].lower(),meta["Version"])
            if k not in wanted:
                continue
            prefix=m[0].split("/")[0].removesuffix(".dist-info")
            tags=[s.split(": ",1)[1] for s in f.read(m[0].replace("METADATA","WHEEL")).decode().splitlines() if s.startswith("Tag: ")]
            for tag in tags:
                if not (tag.startswith(("cp311-","py3-")) or ("abi3" in tag and int(tag.split("-")[0][2:])<=311)):
                    continue
                if not tag.endswith(("-any","-win_amd64")):
                    continue
                dst=wheels/f"{prefix}-{tag}.whl"
                if not dst.exists():
                    shutil.copyfile(p,dst)
                    print(dst.name,flush=True)
                break
    except (zipfile.BadZipFile, PermissionError):
        continue


