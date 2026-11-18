"""gplearn 0.4.3 运行时兼容冒烟测试（Python 3.14 / sklearn 1.8 / numpy 2.4）。
100 合成行 + 自定义 fitness + 自定义函数 + 试验计数器。通过才写 factor_gplearn.py。
临时文件，不入 commit。"""
import numpy as np
from gplearn.genetic import SymbolicRegressor
from gplearn.functions import make_function
from gplearn.fitness import make_fitness

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 3))
y = X[:, 0] ** 2 + np.sin(X[:, 1]) + 0.5 * X[:, 2]

TRIALS = {"n": 0}


def _sp05(x):
    return np.sign(x) * np.sqrt(np.abs(x))


sp05 = make_function(function=_sp05, name="sp05", arity=1)


def _fit(y, y_pred, w):
    TRIALS["n"] += 1
    return -float(np.mean((y - y_pred) ** 2))


fit = make_fitness(function=_fit, greater_is_better=True)

est = SymbolicRegressor(
    population_size=50, generations=3, tournament_size=10,
    function_set=["add", "sub", "mul", "div", "sqrt", "log", "abs", "neg", sp05],
    metric=fit, init_depth=(2, 4), const_range=(-1.0, 1.0),
    parsimony_coefficient=0.002, p_crossover=0.7, p_subtree_mutation=0.1,
    p_hoist_mutation=0.05, p_point_mutation=0.1, max_samples=1.0,
    n_jobs=1, random_state=42, verbose=1,
)
est.fit(X, y)
print("BEST PROGRAM:", est._program)
print("TRIALS COUNTED:", TRIALS["n"])
print("OOS-ish R2 on train:", est.score(X, y))
print("SMOKE_OK")