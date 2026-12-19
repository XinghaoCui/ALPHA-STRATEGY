from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulate import *
f=pd.read_csv(U/'Pricing/results/factors.csv')
f[['month','mktrf','smb','hml','rmw','cma','umd','AP10_B']+[k for k in f if k.startswith(('A5R_','B5R_'))]].to_csv(S/'regressors.csv',index=False)

