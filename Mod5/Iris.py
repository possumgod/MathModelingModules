import numpy as np
from scipy.linalg import solve
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt


X, y = load_iris(return_X_y=True)


def scatter(Xk, mu):
    D = Xk - mu
    return D.T @ D

# 2 class (setosa vs versicolor)
X1, X2 = X[y == 0], X[y == 1]
mu1, mu2 = X1.mean(axis=0), X2.mean(axis=0)
Sw = scatter(X1, mu1) + scatter(X2, mu2)
d = mu1 - mu2
Sb = np.outer(d, d)

print("mu1:", mu1, "\nmu2:", mu2)
print("Sw:\n", Sw, "\nSb:\n", Sb, "\nrank(Sb):", np.linalg.matrix_rank(Sb))

# -1 -> setosa, >= 1 -> versicolor
w = solve(Sw, mu2 - mu1)
w /= np.linalg.norm(w)
mt1, mt2 = w @ mu1, w @ mu2
b = -(mt1 + mt2) / 2
print("\nw*:", w, "\nprojected means:", mt1, mt2, "\nb*:", b)

Xb = np.vstack([X1, X2])
yb = np.r_[-np.ones(50), np.ones(50)]
yhat = np.where(Xb @ w + b < 0, -1, 1)
print("Binary accuracy:", (yhat == yb).mean(), "| errors:", int((yhat != yb).sum()))
print("Largest |weight| is feature index", int(np.argmax(np.abs(w))),
      "(0=sep len, 1=sep wid, 2=pet len, 3=pet wid)")

# three-class LDA
mu = X.mean(axis=0)
mus = [X[y == k].mean(axis=0) for k in range(3)]
SW = sum(scatter(X[y == k], mus[k]) for k in range(3))
SB = sum(50 * np.outer(mus[k] - mu, mus[k] - mu) for k in range(3))
print("\nSW:\n", SW, "\nSB:\n", SB, "\nrank(SB):", np.linalg.matrix_rank(SB))


def trainEval(cols, label):
    Xs = X[:, cols]
    ms = [Xs[y == k].mean(axis=0) for k in range(3)]
    Sigma = sum(scatter(Xs[y == k], ms[k]) for k in range(3)) / 147
    W = np.array([solve(Sigma, m) for m in ms])
    B = np.array([-0.5 * m @ solve(Sigma, m) for m in ms])
    pred = (Xs @ W.T + B).argmax(axis=1)
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    print(f"\n{label} \nW:\n{W}\nb: {B}\nConfusion matrix:\n{cm}")
    print("Misclassified:", int((pred != y).sum()), "| Accuracy:", (pred == y).mean())


trainEval([0, 1, 2, 3], "4 FEATURES")
trainEval([2, 3], "PETAL ONLY (FEATURES 3 & 4)")


print("\nPER-CLASS COVARIANCE")
for k, name in enumerate(["setosa", "versicolor", "virginica"]):
    C = np.cov(X[y == k].T)
    print(f"\n{name} (det = {np.linalg.det(C):.3e}):\n{C}")

def plotOutput(save_path="iris_lda_results.png", show=True):
    names = ["setosa", "versicolor", "virginica"]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # (1) y = w^T x + b
    ax = axes[0]
    proj = Xb @ w + b
    bins = np.linspace(proj.min() - 0.2, proj.max() + 0.2, 30)
    ax.hist(proj[:50], bins=bins, alpha=0.7, color=colors[0], label="setosa")
    ax.hist(proj[50:], bins=bins, alpha=0.7, color=colors[1], label="versicolor")
    ax.axvline(0, color="k", ls="--", label="threshold (y = 0)")
    ax.set(title="Binary neuron: y = w^T x + b",
           xlabel="y", ylabel="count")
    ax.legend()

    # (2) Confusion matrix w/ 4 features
    Sigma = SW / 147
    W4 = np.array([solve(Sigma, m) for m in mus])
    B4 = np.array([-0.5 * m @ solve(Sigma, m) for m in mus])
    pred4 = (X @ W4.T + B4).argmax(axis=1)
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y, pred4):
        cm[t, p] += 1
    ax = axes[1]
    im = ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > 25 else "black", fontsize=13)
    ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="True",
           title=f"3-neuron layer, 4 features ({(pred4 != y).sum()} errors)")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (3) Petal-only decision
    Xp = X[:, [2, 3]]
    mp = [Xp[y == k].mean(axis=0) for k in range(3)]
    Sp = sum(scatter(Xp[y == k], mp[k]) for k in range(3)) / 147
    Wp = np.array([solve(Sp, m) for m in mp])
    Bp = np.array([-0.5 * m @ solve(Sp, m) for m in mp])
    gx, gy = np.meshgrid(np.linspace(0.5, 7.5, 400), np.linspace(-0.1, 2.8, 400))
    grid = np.c_[gx.ravel(), gy.ravel()]
    regions = (grid @ Wp.T + Bp).argmax(axis=1).reshape(gx.shape)
    ax = axes[2]
    ax.contourf(gx, gy, regions, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=colors, alpha=0.2)
    for k in range(3):
        ax.scatter(*Xp[y == k].T, color=colors[k], s=22, label=names[k])
    predp = (Xp @ Wp.T + Bp).argmax(axis=1)
    bad = predp != y
    ax.scatter(*Xp[bad].T, facecolors="none", edgecolors="k", s=130,
               linewidths=1.5, label="misclassified")
    ax.set(title=f"Petal-only decision ({bad.sum()} errors)",
           xlabel="petal length (cm)", ylabel="petal width (cm)")
    ax.legend(loc="upper left")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig

plotOutput()