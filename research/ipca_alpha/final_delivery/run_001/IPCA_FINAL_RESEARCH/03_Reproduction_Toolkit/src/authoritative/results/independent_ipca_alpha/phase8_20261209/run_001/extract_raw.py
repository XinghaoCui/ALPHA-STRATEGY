from pathlib import Path
import re, subprocess
out=Path(__file__).resolve().parent/"raw_daily_cache"
out.mkdir(exist_ok=True)
src=r"E:\Alpha lab data\Data\Data\Supplement_data_IPCA\crsp_daily_raw.rar"
lst=subprocess.check_output(["tar.exe","-tf",src],text=True).splitlines()
names=[n for n in lst if re.fullmatch(r"20(?:0[1-9]|1[0-9]|2[0-5])-\d\d\.parquet",n)]
subprocess.run(["tar.exe","-xf",src,"-C",str(out),*names],check=True)
print(len(names),"months",flush=True)
