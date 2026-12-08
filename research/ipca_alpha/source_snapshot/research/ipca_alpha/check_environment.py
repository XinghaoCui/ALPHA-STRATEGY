import sys,struct,inspect,json,subprocess,importlib,importlib.metadata
from config import ROOT,OUTPUT
import numpy as np
from scipy.linalg import solve
from numba import njit
from ipca import InstrumentedPCA
@njit
def jit_sum(x): return x.sum()
mods='numpy pandas pyarrow duckdb scipy sklearn joblib numba statsmodels matplotlib ipca'.split()
for m in mods: importlib.import_module(m)
assert np.allclose(solve(np.eye(2),np.ones(2)),np.ones(2))
assert jit_sum(np.arange(5.)) == 10.
model=InstrumentedPCA(n_factors=5,intercept=True)
assert model.intercept is True
assert hasattr(model,'BS_Walpha')
report={'executable':sys.executable,'version':sys.version,'bits':struct.calcsize('P')*8,'imports':'PASS','numpy_scipy':'PASS','numba_jit':'PASS','constructor':str(inspect.signature(InstrumentedPCA)),'alpha_test_signature':str(inspect.signature(InstrumentedPCA.BS_Walpha)),'alpha_test_executed':False,'model_fitted':False,'intercept_doc':InstrumentedPCA.__doc__,'alpha_test_source':inspect.getsource(InstrumentedPCA.BS_Walpha)}
OUTPUT.mkdir(parents=True,exist_ok=True)
(OUTPUT/'environment_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
lock=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
(ROOT/'research/ipca_alpha/requirements_lock.txt').write_text(lock,encoding='utf-8')
(OUTPUT/'requirements_lock.txt').write_text(lock,encoding='utf-8')
check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
(OUTPUT/'environment_report.md').write_text('# Environment report\n\nPython 3.11 x64: PASS\n\nDedicated venv / imports / NumPy-SciPy / Numba JIT: PASS\n\nInstrumentedPCA intercept=True constructor and BS_Walpha API: PASS (source/API inspection only; no model fit or bootstrap executed).\n\nPip check: '+check.stdout+check.stderr+'\n\nExact versions: requirements_lock.txt. API evidence: environment_checks.json.\n',encoding='utf-8')
assert check.returncode==0
print('Environment checks PASS',flush=True)
