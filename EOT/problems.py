"""
Problem generators for EOT benchmarks.

Each generator returns (a, b, C):
    a, b : (n,) source and target marginals, sum to 1
    C    : (n, n) cost matrix, normalised to [0, 1]

Usage (via main.py, not directly):
    from problems import build_problem
    a, b, C = build_problem(config["problem"])
"""

import numpy as np


def truncate_marginal(r, support):
    """Keep the `support` largest entries, zero the rest, renormalise.

    Gives a marginal whose effective support is known by construction, which is
    what the sparsity ablations vary.
    """
    out = np.zeros_like(r)
    idx = np.argsort(r)[::-1][:support]
    out[idx] = r[idx]
    return out / out.sum()


def smooth_marginal(r, delta, mode="mixture"):
    """Move mass delta onto the uniform component.

    mixture   r <- (1 - delta) r + delta / n    adds delta/n to each entry
    additive  r <- (r + delta) / (1 + n delta)  adds delta to each entry

    The two coincide at delta_additive = delta_mixture / n, so at equal numeric
    delta the pointwise version is n times the stronger perturbation. "mixture"
    is the default because delta then stays directly comparable with the
    tolerance tau of the effective-sparsity definition.
    """
    if delta <= 0:
        return r
    if mode == "mixture":
        return (1.0 - delta) * r + delta / len(r)
    if mode == "additive":
        return (r + delta) / (1.0 + len(r) * delta)
    raise ValueError(f"Unknown smoothing mode: {mode!r}")


def build_problem(cfg: dict):
    """
    Dispatch to the right generator based on cfg["type"].
    Returns (a, b, C).

    Optional keys under cfg["<type>"], applied to both marginals after
    generation and before the cost matrix is returned:

        truncate    int    keep this many largest entries per marginal
        delta       float  marginal smoothing weight (default 0, no smoothing)
        delta_mode  str    "mixture" (default) or "additive"

    Truncation is applied first, so `truncate: 50, delta: 1e-4` gives an exactly
    sparse marginal that is then smoothed -- the construction the sparsity
    ablations use.
    """
    ptype = cfg["type"]
    # Keys of a problem block that configure the run rather than the problem
    # instance, and so are never passed to a generator.  "solvers" holds that
    # problem's per-solver settings; see run_experiment in main.py.
    _meta = {"rank", "L_H", "max_time", "truncate", "delta", "delta_mode",
             "solvers"}
    def params(key):
        return {k: v for k, v in cfg[key].items() if k not in _meta}
    if ptype == "gaussian":
        a, b, C = generate_gaussian(**params("gaussian"))
    elif ptype == "gene":
        a, b, C = generate_gene(**params("gene"))
    elif ptype in ("kd_dog", "kd_cat", "kd_coffee"):
        # One generator, one config block and one results/ directory per
        # instance.  They are separate problems, not one problem with a
        # parameter: the image and the temperature decide how concentrated
        # the marginals are, which is what the sketch rank has to match.  At
        # T=0.5 the gallery measures an effective support of 4 coordinates
        # for the cat, 15 for the coffee and 76 for the dog (995 for the dog
        # at T=1), so each wants its own rank and L_H and none of them may
        # share filenames with the others.
        a, b, C = generate_knowledge_distillation(**params(ptype))
    else:
        raise ValueError(f"Unknown problem type: {ptype!r}")

    sub = cfg.get(ptype, {})
    support = sub.get("truncate")
    if support:
        a = truncate_marginal(a, int(support))
        b = truncate_marginal(b, int(support))
        print(f"  truncated marginals to {int(support)} nonzeros each "
              f"(s_tau = {int((a > 0).sum() + (b > 0).sum())})")
    delta = float(sub.get("delta", 0.0) or 0.0)
    if delta > 0:
        mode = sub.get("delta_mode", "mixture")
        a = smooth_marginal(a, delta, mode)
        b = smooth_marginal(b, delta, mode)
        print(f"  smoothed marginals with delta={delta:g} ({mode})")
    return a, b, C


def generate_gaussian(n, mean_a, mean_b, std_a, std_b, seed):
    """1D Gaussian marginals on a uniform grid with a random cost matrix."""
    np.random.seed(seed)

    xs = np.linspace(0, 1, n)
    C = np.random.rand(n, n)

    a = np.exp(-0.5 * ((xs - mean_a) / std_a) ** 2) + 1e-10
    b = np.exp(-0.5 * ((xs - mean_b) / std_b) ** 2) + 1e-10

    a /= a.sum()
    b /= b.sum()

    return a, b, C


def generate_gene(min_cells, n_pca_comps, seed):
    """
    Two single cells from PBMC3k as marginals.
    Cost = pairwise L1 distance between genes in PCA space, normalised to [0,1].
    Requires: scanpy
    """
    import scanpy as sc
    from scipy.spatial.distance import cdist

    np.random.seed(seed)

    adata = sc.datasets.pbmc3k()
    sc.pp.filter_genes(adata, min_cells=min_cells)
    sc.pp.log1p(adata)

    idx_a, idx_b = np.random.choice(adata.n_obs, size=2, replace=False)
    a = adata.X[idx_a, :].toarray().flatten()
    b = adata.X[idx_b, :].toarray().flatten()

    print(f"Sparsity of a: {np.mean(a == 0):.4f}")
    print(f"Sparsity of b: {np.mean(b == 0):.4f}")

    a /= a.sum()
    b /= b.sum()

    gene_adata = adata.T
    sc.pp.pca(gene_adata, n_comps=n_pca_comps)
    Z = gene_adata.obsm["X_pca"]

    C = cdist(Z, Z, metric="cityblock")
    C /= C.max()

    return a, b, C


def generate_knowledge_distillation(teacher, student, image, temperature):
    """
    Teacher and student softmax outputs as marginals.
    Cost = pairwise L2 distance between teacher's final-layer class embeddings,
    normalised to [0, 1].
    Requires: torch, torchvision, Pillow
    """
    import torch
    import torch.nn.functional as F
    import torchvision.models as models
    from torchvision import transforms
    from PIL import Image

    model_map = {
        "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
        "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    }

    teacher_fn, teacher_weights = model_map[teacher]
    student_fn, student_weights = model_map[student]

    teacher_model = teacher_fn(weights=teacher_weights).eval()
    student_model = student_fn(weights=student_weights).eval()

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(Image.open(image)).unsqueeze(0)

    with torch.no_grad():
        a = F.softmax(teacher_model(input_tensor).squeeze() / temperature, dim=0).numpy()
        b = F.softmax(student_model(input_tensor).squeeze() / temperature, dim=0).numpy()

        class_embeddings = teacher_model.fc.weight
        C = torch.cdist(class_embeddings, class_embeddings, p=2.0)
        C = (C / C.max()).numpy()

    return a, b, C
