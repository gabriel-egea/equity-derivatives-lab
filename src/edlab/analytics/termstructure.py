import numpy as np


def pca(changes, n_components=3):
    X = np.asarray(changes, dtype=float)
    X = X - X.mean(axis=0)
    cov = np.cov(X, rowvar=False)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    for j in range(V.shape[1]):
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] *= -1
    return {"explained": w[:n_components] / w.sum(), "loadings": V[:, :n_components], "eigenvalues": w[:n_components]}


def slope_ratio(short, long):
    return np.asarray(short, float) / np.asarray(long, float)


def episodes(mask):
    m = np.asarray(mask, dtype=bool)
    starts, lengths = [], []
    i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            starts.append(i)
            lengths.append(j - i)
            i = j
        else:
            i += 1
    return np.array(starts, dtype=int), np.array(lengths, dtype=int)



def state_pca(levels, standardize=True, n_components=3):
    X = np.asarray(levels, float)
    Xc = X - X.mean(axis=0)
    if standardize:
        Xc = Xc / X.std(axis=0, ddof=1)
    out = pca(Xc, n_components)
    out["scores"] = Xc @ out["loadings"]
    return out
