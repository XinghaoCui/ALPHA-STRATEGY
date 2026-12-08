# Resampling design only: never imports or calls an estimator.
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/independent_ipca_alpha/phase3a_inference_validation'


def load_frozen_m0(K):
    if K not in (5, 6):
        raise ValueError('Only predeclared K5 and K6 are in this design')
    baseline = ROOT / 'results/independent_ipca_alpha/l18_alpha_test'
    frozen = json.loads((OUT/'M0_frozen_inventory.json').read_text(encoding='utf-8'))
    for name in ['moments.npz', f'fit_K{K}_unrestricted.npz']:
        assert hashlib.sha256((baseline/name).read_bytes()).hexdigest() == frozen[name]['sha256']
    m = np.load(baseline/'moments.npz')
    u = np.load(baseline/f'fit_K{K}_unrestricted.npz')
    Q, W, N, B_U, F_U, a_U = m['Q'], m['W'], m['N'], u['G'][:, :K], u['F'], u['G'][:, K]
    assert B_U.shape == (19, K) and F_U.shape == (K, len(N))
    for value in [Q, W, N, B_U, F_U, a_U]:
        value.setflags(write=False)
    return Q, W, N, B_U, F_U, a_U


def schedule(T, L, K, draw, master=20261203):
    rng = np.random.default_rng(np.random.SeedSequence([master, 3051, K, L, draw, 0]))
    sources, blocks, starts = [], [], []
    while len(sources) < T:
        start = int(rng.integers(0, T-L+1))
        n = min(L, T-len(sources))
        starts.append(start)
        sources.extend(range(start, start+n))
        blocks.extend([len(starts)-1]*n)
    xi = rng.standard_t(5, T) * np.sqrt(3/5)
    return np.array(sources), np.array(blocks), np.array(starts), xi


def generate_block_Q(Q, W, N, B_U, F_U, a_U, L, K, draw):
    source, block, starts, xi = schedule(len(N), L, K, draw)
    D = Q-np.einsum('ijt,jt->it', W, B_U@F_U+a_U[:, None])
    null = np.einsum('ijt,jt->it', W, B_U@F_U)
    return null+D[:, source]*(N[source]/N)[None, :]*xi, {
        'source': source, 'block': block, 'starts': starts, 'xi': xi}


def main():
    T = 292
    N = np.arange(T)+2000
    D = np.random.default_rng(73).normal(size=(19, T))
    rows = []
    for L in [6, 12, 24]:
        for K in [5, 6]:
            s, block, starts, xi = schedule(T, L, K, 0)
            s2, _, _, xi2 = schedule(T, L, K, 0)
            assert np.array_equal(s, s2) and np.array_equal(xi, xi2)
            assert ((s >= 0) & (s < T)).all() and len(s) == T
            for b in np.unique(block):
                assert (np.diff(s[block == b]) == 1).all()
            err = np.max(abs(D[:, s]*(N[s]/N)[None, :]*xi-(D[:, s]*N[s])*xi/N))
            assert err < 1e-12
            rows.append(dict(K=K, block_length=L, contiguous=True, no_wrap=True,
                             last_block_length=int((block == block[-1]).sum()),
                             scaling_error=float(err), reproducible=True, fits_executed=0))
    pd.DataFrame(rows).to_csv(OUT/'block_resampler_structural_checks.csv', index=False)
    baseline = pd.read_csv(ROOT/'results/independent_ipca_alpha/l18_alpha_test/alpha_test_summary.csv')
    comparison = []
    for K in [5, 6]:
        r = baseline[baseline.K == K].iloc[0]
        comparison.append(dict(panel='M0', K=K, method='independent-month M0', block_length=1,
                               status='existing immutable result', B=1000,
                               p_empirical=r.p_paper, p_corrected=r.p_adjusted))
        for L in [6, 12, 24]:
            comparison.append(dict(panel='TBD audited selection', K=K, method='noncircular moving-block + original iid t5',
                                   block_length=L, status='DESIGN ONLY / NOT RUN / methodology gate pending',
                                   B=0, p_empirical=np.nan, p_corrected=np.nan))
    pd.DataFrame(comparison).to_csv(OUT/'bootstrap_comparison.csv', index=False)
    print('BLOCK RESAMPLER STRUCTURAL CHECKS PASS; NO FIT OR FORMAL BOOTSTRAP')


if __name__ == '__main__':
    main()
