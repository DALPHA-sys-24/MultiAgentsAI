"""
Figures et tableau récapitulatif d'une campagne (ou de dossiers donnés à la main), sans Jupyter.

Pour chaque groupe (dataset, arch, K) d'une campagne, dans results/<campagne>/<dataset>/<arch>_<K>agents/figures/ :

    summary.csv                      une ligne par (méthode, point de la grille) et pour le grand modèle
    accuracy_vs_<param>.png/.pdf     consensus et agent médian selon chaque paramètre balayé (alpha, lr...),
                                     une courbe par méthode, grand modèle seul en pointillés
    diversity_vs_<param>.png/.pdf    désaccord entre agents selon ce paramètre
    paired_difference.png/.pdf       écart d'accuracy avec le grand modèle, graine par graine
    learning_curves.png/.pdf         accuracy de validation par époque, un panneau par méthode
    (num_agents balayé) results/<campagne>/<dataset>/figures/<arch>_accuracy_vs_num_agents : accuracy selon K
    confidence_*                     poids de confiance w_k (si confidence_weights: true) : max_k w_k et poids sur
                                     les agents justes par époque et selon chaque paramètre
    confidence/<méthode>_<point>_weights_per_agent_<val|train>   w_k de chaque agent par époque, un panneau par graine
    confidence/<méthode>_<point>_weights_per_class_<val|train>   w_k par classe x agent à la dernière époque, par graine

Toutes les statistiques : médiane et bande des quantiles 5 % / 95 % sur les graines.

    from collaborative_learning.evaluation.plots import plot_campaign, plot_run_dirs
    plot_campaign(Campaign("lr_sweep"))
    plot_run_dirs(["results/.../dml/alpha1", "results/.../dml/alpha10"], reference_dir=..., out_dir="figures")
"""
import csv
import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)
logging.getLogger("fontTools").setLevel(logging.WARNING)   # sinon le sous-ensemble de polices du PDF remplit les logs

Q_LO, Q_HI = 0.05, 0.95
# Une couleur par méthode, la même dans toutes les figures et les notebooks ; grand modèle en gris foncé.
# Chaque méthode a aussi sa gamme (clair -> foncé) quand elle a plusieurs courbes (plusieurs alpha, lr...).
# Variantes de l'interaction globale : bleu / vert / turquoise / rose ; DML orange ; indépendants violet ;
# interaction locale : or / brun / rouge / indigo.
METHOD_COLORS = {"global_interaction": "#2a78d6", "dml": "#eb6834", "independent": "#9b59b6",
                 "global_interaction_additive": "#1baf7a", "global_interaction_kl": "#0e9aa7",
                 "global_interaction_kl_additive": "#d6457a",
                 "local_interaction": "#c9a227", "local_interaction_additive": "#8c564b",
                 "local_interaction_kl": "#c0392b", "local_interaction_kl_additive": "#4b5bb5"}
METHOD_CMAPS = {"global_interaction": "Blues", "dml": "Oranges", "independent": "Purples",
                "global_interaction_additive": "Greens", "global_interaction_kl": "GnBu",
                "global_interaction_kl_additive": "RdPu",
                "local_interaction": "YlOrBr", "local_interaction_additive": "copper_r",
                "local_interaction_kl": "Reds", "local_interaction_kl_additive": "PuBu"}
COLORS = ["#c9a227", "#8c564b", "#5c6bc0", "#7f7f7f"]          # autres méthodes, dans l'ordre
OTHER_CMAPS = ["YlOrBr", "copper_r", "Purples", "Greys"]
BIG_COLOR = "#3a3935"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
INDEPENDENT = "independent"
METHOD_LABELS = {"global_interaction": "interaction globale", "dml": "DML", INDEPENDENT: "agents indépendants",
                 "global_interaction_additive": "interaction globale (additive)",
                 "global_interaction_kl": "interaction globale KL",
                 "global_interaction_kl_additive": "interaction globale KL (additive)",
                 "local_interaction": "interaction locale", "local_interaction_additive": "interaction locale (additive)",
                 "local_interaction_kl": "interaction locale KL",
                 "local_interaction_kl_additive": "interaction locale KL (additive)"}
PARAM_LABELS = {"alpha": "alpha  (0 = agents indépendants en cross-entropy)",
                "lr": "learning rate des agents (échelle log)",
                "temperature": "température τ des poids de confiance w_k = softmax(−H_k / τ)  (échelle log)"}
LOG_PARAMS = ("lr", "weight_decay", "temperature")
# Poids de confiance enregistrés à chaque époque (validation) : valeur de l'époque évaluée sur le test
CONFIDENCE_KEYS = {"w_max": "val_w_max", "w_on_correct": "val_w_on_correct"}
CONFIDENCE_DIR = "confidence_weights"      # <dossier du run>/confidence_weights/<tâche>.npz (experiments/common.py)
CONFIDENCE_SETS = {"val": "validation", "train": "train"}
CLASS_NAMES = {
    "mnist": [str(d) for d in range(10)],
    "fashion_mnist": ["T-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac",
                      "bottine"],
    "cifar10": ["avion", "auto", "oiseau", "chat", "cerf", "chien", "grenouille", "cheval", "bateau", "camion"],
}


# =============================================================================
# LECTURE
# =============================================================================

def _read_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


METHOD_ORDER = ["global_interaction", "global_interaction_additive", "global_interaction_kl",
                "global_interaction_kl_additive", "local_interaction", "local_interaction_additive",
                "local_interaction_kl", "local_interaction_kl_additive", "dml", INDEPENDENT]   # même couleur d'une figure à l'autre


def method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _other_index(method: str) -> int:
    if method not in METHOD_ORDER:
        METHOD_ORDER.append(method)
    return [m for m in METHOD_ORDER if m not in METHOD_COLORS].index(method)


def method_color(method: str) -> str:
    if method in METHOD_COLORS:
        return METHOD_COLORS[method]
    return COLORS[_other_index(method) % len(COLORS)]


def method_ramp(method: str, n: int) -> list:
    """n nuances de la couleur de la méthode (clair -> foncé), pour plusieurs courbes d'une même méthode."""
    import matplotlib.pyplot as plt
    if n <= 1:
        return [method_color(method)]
    name = METHOD_CMAPS.get(method) or OTHER_CMAPS[_other_index(method) % len(OTHER_CMAPS)]
    return list(plt.get_cmap(name)(np.linspace(0.45, 0.95, n)))


def load_entry(run_dir: str, method: Optional[str] = None, point: Optional[Dict[str, Any]] = None) -> Optional[dict]:
    """Un dossier de K agents fusionné : config, résultats, méthode et valeurs de la grille."""
    cfg, res = _read_json(os.path.join(run_dir, "config.json")), _read_json(os.path.join(run_dir, "results.json"))
    if cfg is None or res is None or not res.get("runs"):
        if res is not None and res.get("failed_runs"):
            log.warning("[figures] %s : tous les runs ont divergé ou se sont effondrés", run_dir)
        return None
    method = method or res.get("method") or cfg.get("method") or f"{cfg.get('loss_type')}_{cfg.get('loss_form')}"
    return {"dir": run_dir, "config": cfg, "results": res, "method": method, "point": dict(point or {})}


def load_reference(run_dir: Optional[str]) -> Optional[dict]:
    if not run_dir:
        return None
    cfg, res = _read_json(os.path.join(run_dir, "config.json")), _read_json(os.path.join(run_dir, "results.json"))
    if cfg is None or res is None or not res.get("runs"):
        return None
    return {"dir": run_dir, "config": cfg, "results": res, "lr": cfg.get("lr")}


def stats(values) -> tuple:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return (np.nan, np.nan, np.nan)
    return float(np.median(v)), float(np.quantile(v, Q_LO)), float(np.quantile(v, Q_HI))


def rows_of(entry: dict) -> List[dict]:
    """Une ligne par (alpha, graine), avec les valeurs de la grille du dossier."""
    out = []
    for r in entry["results"]["runs"]:
        row = dict(r)
        row.update({k: v for k, v in entry["point"].items() if k != "alpha"})
        for i, acc in enumerate(r.get("accuracy_agents") or []):
            row[f"accuracy_agent{i + 1}"] = acc            # agents hétérogènes : un panneau par agent
        hist = r.get("history") or {}
        epoch = (r.get("best_epoch") or 0) - 1 if r.get("evaluated_on") == "best" else -1
        for name, key in CONFIDENCE_KEYS.items():
            if hist.get(key):
                row[name] = hist[key][epoch]
        agent_acc = [hist[k][epoch] for k in sorted(hist) if k.startswith("val_accuracy_agent") and hist[k]]
        if agent_acc and "w_on_correct" in row:
            row["frac_correct"] = float(np.mean(agent_acc))     # part d'agents justes (= w_on_correct si w uniforme)
        out.append(row)
    return out


def has_confidence(entries) -> bool:
    return any("w_max" in row for e in entries for row in rows_of(e))


def value_of(entry: dict, row: dict, param: str):
    if param == "alpha":
        return float(row["alpha"])
    if param in entry["point"]:
        return entry["point"][param]
    value = entry["config"].get(param)
    return value[0] if isinstance(value, list) and len(set(map(str, value))) == 1 else value


# =============================================================================
# FIGURES
# =============================================================================

def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, out_dir: str, name: str, formats: Sequence[str]) -> List[str]:
    """Écriture atomique (fichier temporaire puis remplacement)."""
    paths = []
    for fmt in formats:
        path = os.path.join(out_dir, f"{name}.{fmt}")
        tmp = f"{path}.{os.getpid()}.tmp.{fmt}"
        fig.savefig(tmp, dpi=200, bbox_inches="tight", facecolor=SURFACE)
        os.replace(tmp, path)
        paths.append(path)
    return paths


def _reference_band(ax, reference, key="accuracy", scale=100):
    if not reference:
        return
    m, lo, hi = stats([r[key] * scale for r in reference["results"]["runs"] if r.get(key) is not None])
    ax.axhspan(lo, hi, color=BIG_COLOR, alpha=0.08, lw=0)
    lr = reference.get("lr")
    label = "grand modèle seul" + (f" (lr* = {power_of_ten(lr)})" if isinstance(lr, (int, float)) and lr > 0 else "")
    ax.axhline(m, color=BIG_COLOR, ls=":", lw=2, label=label)


def series_by_method(entries, param: str, other_params: Sequence[str]) -> Dict[str, Dict[Any, list]]:
    """
    {libellé de courbe: {valeur du paramètre: [lignes]}}. Une courbe par méthode (et par valeur des
    autres paramètres balayés). En abscisse alpha, les agents indépendants (alpha = 0) sont le premier
    point de chaque méthode.
    """
    series: Dict[str, Dict[Any, list]] = {}
    others = [e for e in entries if e["method"] != INDEPENDENT]
    share_independent = param == "alpha" and bool(others)
    methods = []
    for e in others:
        if e["method"] not in methods:
            methods.append(e["method"])

    def label_of(method, e, row):
        fixed = ", ".join(f"{p} = {fmt(value_of(e, row, p))}" for p in other_params)
        return method, method_label(method) + (f" ({fixed})" if fixed else "")

    for e in entries:
        for row in rows_of(e):
            targets = methods if (share_independent and e["method"] == INDEPENDENT) else [e["method"]]
            for method in targets:
                series.setdefault(label_of(method, e, row), {}).setdefault(value_of(e, row, param), []).append(row)
    return series


def power_of_ten(value: float) -> str:
    """0.001 -> $10^{-3}$ ; 0.0003 -> $3 \\times 10^{-4}$ (graduations des axes en échelle log)."""
    exponent = int(np.floor(np.log10(value) + 1e-9))
    mantissa = value / 10 ** exponent
    if abs(mantissa - round(mantissa)) < 1e-6:
        mantissa = round(mantissa)
    if mantissa == 1:
        return f"$10^{{{exponent}}}$"
    return f"${mantissa:g} \\times 10^{{{exponent}}}$"


def fmt(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def plot_vs_param(entries, reference, param, keys, titles, ylabel, other_params=(), scale=100, show_reference=True):
    import matplotlib.pyplot as plt
    series = series_by_method(entries, param, other_params)
    by_method_color = len({m for m, _ in series}) == len(series)   # une courbe par méthode : sa couleur
    values = sorted({v for s in series.values() for v in s})
    log_x = param in LOG_PARAMS and all(isinstance(v, (int, float)) and v > 0 for v in values)
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.2), squeeze=False, sharey=True)
    shades = {}
    for method, label in series:
        shades.setdefault(method, []).append(label)
    shade = {(m, l): c for m, labels in shades.items() for l, c in zip(labels, method_ramp(m, len(labels)))}
    for ax, key, title in zip(axes[0], keys, titles):
        for i, ((method, label), by_value) in enumerate(series.items()):
            color = method_color(method) if by_method_color else shade[(method, label)]
            xs = sorted(by_value)
            s = np.array([stats([r.get(key) * scale for r in by_value[x] if r.get(key) is not None]) for x in xs])
            pos = xs if log_x else [values.index(x) for x in xs]
            ax.fill_between(pos, s[:, 1], s[:, 2], color=color, alpha=0.15, lw=0)
            ax.plot(pos, s[:, 0], color=color, marker="o", ms=6, mec=SURFACE, mew=1.2, lw=2, label=label)
        if show_reference:
            _reference_band(ax, reference)
        if log_x:
            ax.set_xscale("log")
            ax.set_xticks(values, [power_of_ten(v) for v in values])
            ax.minorticks_off()
        else:
            ax.set_xticks(range(len(values)), [fmt(v) for v in values])
            ax.set_xlim(-0.3, len(values) - 0.7)
        ax.set_xlabel(PARAM_LABELS.get(param, param), color=INK)
        ax.set_title(title, color=INK, loc="left", fontweight="bold")
        _style(ax)
    axes[0][0].set_ylabel(ylabel, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 0.92), frameon=False)
    fig.tight_layout()
    return fig


def constant_keys(entries) -> set:
    """Valeurs de la grille identiques pour tous les dossiers (ex. alpha = 1 dans lr_sweep) : inutiles dans les noms."""
    keys = {k for e in entries for k in e["point"]}
    return {k for k in keys if len({fmt(e["point"].get(k)) for e in entries}) == 1}


def point_label(e: dict, hide=(), sep="=") -> str:
    return ", ".join(f"{'α' if k == 'alpha' else k}{sep}{fmt(v)}" for k, v in e["point"].items() if k not in hide)


def entry_name(e: dict, hide=()) -> str:
    """Nom lisible d'un dossier : méthode et valeurs de la grille (sauf celles de `hide`)."""
    point = point_label(e, hide)
    if not point and not e["point"]:
        alphas = sorted({float(r["alpha"]) for r in e["results"]["runs"]})
        point = "α=" + "/".join(fmt(a) for a in alphas)
    return f"{method_label(e['method'])} {point}".strip()


def plot_paired(entries, reference):
    """Écart d'accuracy du consensus avec le grand modèle (sinon les agents indépendants), même graine."""
    import matplotlib.pyplot as plt
    if reference:
        ref_name = "grand modèle seul"
        ref = {r["seed"]: r["accuracy"] for r in reference["results"]["runs"]}
    else:
        base = [r for e in entries if e["method"] == INDEPENDENT for r in e["results"]["runs"]]
        if not base:
            return None
        ref_name, ref = "agents indépendants", {r["seed"]: r["accuracy_consensus"] for r in base}
    rows = []
    hide = constant_keys(entries)
    for e in entries:
        if not reference and e["method"] == INDEPENDENT:
            continue
        for alpha in sorted({float(r["alpha"]) for r in e["results"]["runs"]}):
            diffs = [(r["accuracy_consensus"] - ref[r["seed"]]) * 100
                     for r in e["results"]["runs"] if float(r["alpha"]) == alpha and r["seed"] in ref]
            if diffs:
                name = entry_name(e, hide) if e["point"] else f"{method_label(e['method'])} α={fmt(alpha)}"
                rows.append((name, method_color(e["method"]), np.array(diffs)))
    if not rows:
        return None
    rows.sort(key=lambda r: np.median(r[2]))
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.5))
    for i, (name, color, diffs) in enumerate(rows):
        jitter = np.linspace(-0.15, 0.15, len(diffs)) if len(diffs) > 1 else [0.0]
        ax.plot(diffs, i + np.asarray(jitter), "o", ms=7, color=color, mec=SURFACE, mew=1.5)
        ax.plot(np.median(diffs), i, "|", ms=18, mew=2.5, color=INK)
        wins = int((diffs > 0).sum())
        ax.annotate(f"{np.median(diffs):+.2f}  ({wins}/{len(diffs)})", (1.0, i), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel(f"écart d'accuracy du consensus avec « {ref_name} » (points), même graine", color=INK)
    ax.set_title("Différence appariée par graine (trait : médiane ; à droite : médiane et graines gagnées)",
                 color=INK, loc="left", fontweight="bold", fontsize=10.5)
    _style(ax, grid_axis="x")
    fig.tight_layout()
    return fig


def _curve(ax, histories, color, label, ls="-", band=True):
    from matplotlib.ticker import MaxNLocator
    m = min(len(h) for h in histories)
    arr = np.array([h[:m] for h in histories]) * 100
    x = np.arange(1, m + 1)
    if band:
        ax.fill_between(x, np.quantile(arr, Q_LO, 0), np.quantile(arr, Q_HI, 0), color=color, alpha=0.12, lw=0)
    ax.plot(x, np.median(arr, 0), color=color, lw=2, ls=ls, label=label)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_learning_curves(entries, reference, key="val_accuracy", ylabel=None, hline=None):
    """
    Un panneau par méthode, une courbe par point de la grille (bleu clair -> foncé), grand modèle en pointillés.
    `key` : clé de l'historique (val_accuracy, val_w_max...) ; `hline` : (valeur en %, libellé) en tirets gris.
    """
    import matplotlib.pyplot as plt
    methods = []
    for e in entries:
        if e["method"] not in methods:
            methods.append(e["method"])
    n = len(methods)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4 * nrows), squeeze=False, sharey=True)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    ref_hist = [r["history"][key] for r in reference["results"]["runs"] if r.get("history", {}).get(key)] \
        if reference else []
    hide = constant_keys(entries)
    for ax, method in zip(axes.flat, methods):
        curves = []
        for e in entries:
            if e["method"] != method:
                continue
            for alpha in sorted({float(r["alpha"]) for r in e["results"]["runs"]}):
                hs = [r["history"][key] for r in e["results"]["runs"]
                      if float(r["alpha"]) == alpha and r["history"].get(key)]
                if hs:
                    label = point_label(e, hide, sep=" = ") or f"α = {fmt(alpha)}"
                    curves.append((label, hs))
        ramp = method_ramp(method, len(curves))
        for color, (label, hs) in zip(ramp, curves):
            _curve(ax, hs, color, label)
        if ref_hist:
            _curve(ax, ref_hist, BIG_COLOR, "grand modèle seul", ls=":")
        if hline:
            ax.axhline(hline[0], color=MUTED, ls="--", lw=1, label=hline[1])
        ax.set_title(method_label(method), color=INK, loc="left", fontweight="bold")
        ax.set_xlabel("époque", color=INK)
        ax.legend(frameon=False, fontsize=8.5)
        _style(ax)
    for row in axes:
        row[0].set_ylabel(ylabel or ("accuracy de validation (%)" + (" — consensus" if key == "val_accuracy" else "")),
                          color=INK)
    fig.tight_layout()
    return fig


# =============================================================================
# POIDS DE CONFIANCE PAR AGENT ET PAR CLASSE
# =============================================================================

def load_confidence(entry: dict) -> Dict[str, dict]:
    """Poids de confiance de chaque run du dossier : {"alpha<a>_seed<s>": {clé: tableau}} (vide si absents)."""
    folder = os.path.join(entry["dir"], CONFIDENCE_DIR)
    out = {}
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        if name.endswith(".npz"):
            with np.load(os.path.join(folder, name)) as f:
                out[name[:-4]] = {k: f[k] for k in f.files}
    return out


def _task_key(task_id: str):
    alpha, _, seed = task_id.partition("_seed")
    try:
        return float(alpha.replace("alpha", "")), int(seed)
    except ValueError:
        return (np.inf, task_id)


def _panel_title(task_id: str) -> str:
    alpha, seed = _task_key(task_id)
    return f"α = {fmt(alpha)}, graine {seed}" if isinstance(seed, int) else task_id


def _panels(n: int, width: float, height: float, sharey=True):
    import matplotlib.pyplot as plt
    ncols = min(n, 5)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows), squeeze=False, sharey=sharey)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def plot_agent_weights(entry: dict, which: str = "val", confidence: Optional[dict] = None):
    """w_k de chaque agent par époque (moyenne sur tout l'ensemble), un panneau par run. None si pas de données."""
    confidence = confidence if confidence is not None else load_confidence(entry)
    runs = sorted((t for t, a in confidence.items() if f"{which}_overall" in a), key=_task_key)
    if not runs:
        return None
    from matplotlib.ticker import MaxNLocator
    fig, axes = _panels(len(runs), 4.4, 3.4)
    for ax, task in zip(axes.flat, runs):
        arr = confidence[task]
        w = arr[f"{which}_overall"] * 100                      # (époques, K)
        k = w.shape[1]
        for i, color in enumerate(method_ramp(entry["method"], k)):
            ax.plot(arr["epochs"], w[:, i], color=color, lw=1.8, label=f"agent {i + 1}")
        ax.axhline(100 / k, color=MUTED, ls="--", lw=1, label=f"uniforme (1/K = {100 / k:.0f} %)")
        ax.set_title(_panel_title(task), color=INK, loc="left", fontsize=10)
        ax.set_xlabel("époque", color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style(ax)
    for row in axes:
        row[0].set_ylabel(f"poids moyen w_k ({CONFIDENCE_SETS.get(which, which)}, %)", color=INK)
    axes.flat[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(f"{entry_name(entry)} — poids de confiance de chaque agent", color=INK, x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_class_weights(entry: dict, which: str = "val", epoch: int = -1, confidence: Optional[dict] = None):
    """
    w_k moyen par classe (lignes) et par agent (colonnes) à une époque (défaut : la dernière), un panneau par run.
    Un agent qui se spécialise sur des classes y apparaît en foncé. None si pas de données.
    """
    import matplotlib.pyplot as plt
    confidence = confidence if confidence is not None else load_confidence(entry)
    runs = sorted((t for t, a in confidence.items() if f"{which}_per_class" in a), key=_task_key)
    if not runs:
        return None
    mats = [confidence[t][f"{which}_per_class"][epoch] * 100 for t in runs]     # (C, K)
    n_classes, k = mats[0].shape
    names = CLASS_NAMES.get(entry["config"].get("dataset"), [])
    names = names if len(names) == n_classes else [str(c) for c in range(n_classes)]
    vmax = max(float(m.max()) for m in mats)
    vmin = min(float(m.min()) for m in mats)
    cmap = METHOD_CMAPS.get(entry["method"]) or OTHER_CMAPS[_other_index(entry["method"]) % len(OTHER_CMAPS)]
    fig, axes = _panels(len(runs), 0.75 * k + 1.6, 0.32 * n_classes + 1.2)
    im = None
    for ax, task, m in zip(axes.flat, runs, mats):
        im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        if n_classes * k <= 400:
            for c in range(n_classes):
                for i in range(k):
                    v = m[c, i]
                    ax.text(i, c, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                            color=SURFACE if v > vmin + 0.6 * (vmax - vmin) else INK)
        ax.set_xticks(range(k), [f"agent {i + 1}" for i in range(k)], fontsize=8)
        ax.set_yticks(range(n_classes), names, fontsize=8)
        epochs = confidence[task]["epochs"]
        ax.set_title(f"{_panel_title(task)} — époque {int(epochs[epoch])}", color=INK, loc="left", fontsize=9.5)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(f"{entry_name(entry)} — poids w_k par classe ({CONFIDENCE_SETS.get(which, which)}, %, "
                 f"uniforme = {100 / k:.0f})", color=INK, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="w_k moyen (%)")
    return fig


def _confidence_slug(entry: dict) -> str:
    point = os.path.basename(os.path.normpath(entry["dir"]))
    return entry["method"] if point == entry["method"] else f"{entry['method']}_{point}"


def plot_confidence_details(entries, out_dir: str, formats: Sequence[str] = ("png", "pdf")) -> Dict[str, List[str]]:
    """Figures w_k par agent et par classe de chaque dossier, dans <out_dir>/confidence/."""
    import matplotlib.pyplot as plt
    out = {}
    folder = os.path.join(out_dir, "confidence")
    for e in entries:
        confidence = load_confidence(e)
        if not confidence:
            continue
        os.makedirs(folder, exist_ok=True)
        slug = _confidence_slug(e)
        sets = [s for s in CONFIDENCE_SETS if any(f"{s}_overall" in a for a in confidence.values())]
        for which in sets:
            for kind, fn in (("weights_per_agent", plot_agent_weights), ("weights_per_class", plot_class_weights)):
                fig = fn(e, which, confidence=confidence)
                if fig is not None:
                    name = f"{slug}_{kind}_{which}"
                    out[f"confidence/{name}"] = _save(fig, folder, name, formats)
                    plt.close(fig)
    return out


# =============================================================================
# TABLEAU
# =============================================================================

SUMMARY_METRICS = [("consensus", "accuracy_consensus"), ("mean_ensemble", "accuracy_mean_ensemble"),
                   ("agent_median", "accuracy_agent_median"), ("agent_best", "accuracy_agent_best"),
                   ("disagreement", "disagreement"), ("nll_consensus", "nll_consensus"),
                   ("ece_consensus", "ece_consensus")]


def agent_columns(entries) -> List[str]:
    """Nom de chaque agent pour summary.csv : agent1_resnet32, agent2_mobilenetv2... (même K dans un groupe)."""
    cfg = entries[0]["config"] if entries else {}
    archs = str(cfg.get("arch", "")).split("+")
    k = int(cfg.get("num_agents") or len(archs))
    archs = archs if len(archs) == k else archs[:1] * k
    return [f"agent{i + 1}_{a}" for i, a in enumerate(archs)]


def write_summary_csv(entries, reference, params: Sequence[str], path: str) -> None:
    header = ["method", *params, "alpha", "loss", "strategy", "n_seeds", "n_diverged", "n_collapsed", "run_dir"]
    for name, _ in SUMMARY_METRICS:
        header += [f"{name}_median", f"{name}_q05", f"{name}_q95"]
    agents = agent_columns(entries)           # accuracy de chaque agent (utile surtout pour des agents hétérogènes)
    for name in agents:
        header += [f"{name}_median", f"{name}_q05", f"{name}_q95"]
    rows = []
    for e in entries:
        by_alpha = {}
        for r in e["results"]["runs"]:
            by_alpha.setdefault(float(r["alpha"]), []).append(r)
        for a in sorted(by_alpha):
            rs = by_alpha[a]
            counts = (e["results"].get("summary") or {}).get(f"{a:g}") or {}
            row = [e["method"], *[fmt(value_of(e, rs[0], p)) for p in params], fmt(a),
                   f"{rs[0].get('loss_type')} ({rs[0].get('loss_form')})", rs[0].get("strategy"), len(rs),
                   counts.get("n_diverged", 0), counts.get("n_collapsed", 0), e["dir"]]
            for _, key in SUMMARY_METRICS:
                row += [f"{v:.6g}" for v in stats([r.get(key) for r in rs])]
            for i in range(len(agents)):
                row += [f"{v:.6g}" for v in stats([(r.get("accuracy_agents") or [None] * len(agents))[i] for r in rs])]
            rows.append(row)
    if reference:
        runs = reference["results"]["runs"]
        lr = reference.get("lr")
        summary = reference["results"].get("summary") or {}
        row = ["grand modèle seul", *[fmt(lr) if p == "lr" else "" for p in params], "",
               reference["config"].get("loss", "ce"), "", len(runs), summary.get("n_diverged", 0),
               summary.get("n_collapsed", 0), reference["dir"]]
        for name, _ in SUMMARY_METRICS:
            key = {"consensus": "accuracy", "nll_consensus": "nll", "ece_consensus": "ece"}.get(name)
            row += [f"{v:.6g}" for v in stats([r[key] for r in runs])] if key else ["", "", ""]
        row += ["", "", ""] * len(agents)
        rows.append(row)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


# =============================================================================
# POINTS D'ENTRÉE
# =============================================================================

def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10.5, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "text.color": INK, "pdf.fonttype": 42})
    return plt


def plot_entries(entries, reference, params: Sequence[str], out_dir: str, title: str,
                 formats: Sequence[str] = ("png", "pdf")) -> Dict[str, List[str]]:
    """Toutes les figures d'un groupe : `params` = paramètres balayés (une figure selon chacun)."""
    plt = _setup_matplotlib()
    if not entries:
        log.info("[figures] aucun résultat pour %s", title)
        return {}
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    path = os.path.join(out_dir, "summary.csv")
    write_summary_csv(entries, reference, [p for p in params if p != "alpha"], path)
    out["summary"] = [path]
    agents = agent_columns(entries)
    heterogeneous = "+" in str(entries[0]["config"].get("arch", ""))
    for param in params:
        others = [p for p in params if p != param]
        if heterogeneous:      # agents différents : la médiane sur K mélangerait les architectures
            keys = ["accuracy_consensus"] + [f"accuracy_agent{i + 1}" for i in range(len(agents))]
            titles = [f"Consensus — {title}"] + [f"Agent {i + 1} : {a.split('_', 1)[1]}" for i, a in enumerate(agents)]
        else:
            keys = ["accuracy_consensus", "accuracy_agent_median"]
            titles = [f"Consensus — {title}", "Agent médian (un agent seul)"]
        fig = plot_vs_param(entries, reference, param, keys, titles, "accuracy de test (%)", other_params=others)
        out[f"accuracy_vs_{param}"] = _save(fig, out_dir, f"accuracy_vs_{param}", formats)
        plt.close(fig)
        fig = plot_vs_param(entries, reference, param, ["disagreement"], [f"Diversité des agents — {title}"],
                            "désaccord entre agents (%)", other_params=others, show_reference=False)
        out[f"diversity_vs_{param}"] = _save(fig, out_dir, f"diversity_vs_{param}", formats)
        plt.close(fig)
    fig = plot_paired(entries, reference)
    if fig is not None:
        out["paired_difference"] = _save(fig, out_dir, "paired_difference", formats)
        plt.close(fig)
    fig = plot_learning_curves(entries, reference)
    out["learning_curves"] = _save(fig, out_dir, "learning_curves", formats)
    plt.close(fig)
    if has_confidence(entries):        # poids de confiance w_k (confidence_weights: true, runs depuis le 2026-11-19)
        k = int(entries[0]["config"].get("num_agents", 0)) or 1
        fig = plot_learning_curves(entries, None, key="val_w_max", hline=(100 / k, f"uniforme (1/K = {100 / k:.0f} %)"),
                                   ylabel="poids du plus confiant, max_k w_k (%)")
        out["confidence_max_curves"] = _save(fig, out_dir, "confidence_max_curves", formats)
        plt.close(fig)
        fig = plot_learning_curves(entries, None, key="val_w_on_correct",
                                   ylabel="poids sur les agents justes, Σ w_k 1[juste] (%)")
        out["confidence_correct_curves"] = _save(fig, out_dir, "confidence_correct_curves", formats)
        plt.close(fig)
        for param in params:
            others = [p for p in params if p != param]
            fig = plot_vs_param(entries, reference, param, ["w_max", "w_on_correct", "frac_correct"],
                                [f"Poids du plus confiant — {title}", "Poids sur les agents justes",
                                 "Part d'agents justes (référence : w uniforme)"],
                                "validation, époque évaluée (%)", other_params=others, show_reference=False)
            out[f"confidence_vs_{param}"] = _save(fig, out_dir, f"confidence_vs_{param}", formats)
            plt.close(fig)
    out.update(plot_confidence_details(entries, out_dir, formats))
    log.info("[figures] %s -> %s", title, os.path.abspath(out_dir))
    for name, paths in out.items():
        log.info("  %-22s %s", name, ", ".join(os.path.basename(x) for x in paths))
    return out


def swept_params(campaign) -> List[str]:
    """Paramètres de la grille qui prennent au moins deux valeurs (hors dataset / arch / K : groupes)."""
    return [k for k, v in campaign.grid.items() if len(v) >= 2 and k not in ("dataset", "arch", "num_agents")]


def campaign_groups(campaign) -> Dict[tuple, dict]:
    """
    Résultats fusionnés d'une campagne, par groupe (dataset, arch, K) :
    {"entries": [un par méthode et point], "reference": grand modèle ou None, "dir": dossier du groupe}.
    Sert aux figures et aux notebooks.
    """
    groups: Dict[tuple, list] = {}
    for run in campaign.runs():
        if run.experiment == "collaboration":
            groups.setdefault(run.group, []).append(run)
    out = {}
    for group, runs in groups.items():
        ref_run = campaign.reference_for(runs[0])
        out[group] = {
            "entries": [e for e in (load_entry(r.run_dir, r.method, r.point) for r in runs) if e is not None],
            "reference": load_reference(ref_run.run_dir) if ref_run else None,
            "dir": os.path.dirname(os.path.dirname(runs[0].run_dir)),
        }
    return out


def group_title(dataset: str, arch: str, k: int) -> str:
    return f"{arch.replace('+', ' + ')} — {dataset}" if "+" in arch else f"{k} × {arch} — {dataset}"


def plot_vs_num_agents(groups: Dict[int, dict], title: str, scale=100):
    """
    Accuracy selon le nombre d'agents K (consensus et agent médian), une courbe par méthode et point de la
    grille ; grand modèle de chaque K (autant de paramètres que les K agents) en pointillés gris.
    `groups` : {K: {"entries": [...], "reference": ...}} pour un même dataset et une même architecture.
    """
    import matplotlib.pyplot as plt
    ks = sorted(groups)
    all_entries = [e for g in groups.values() for e in g["entries"]]
    hide = constant_keys(all_entries) | {"num_agents"}
    series: Dict[tuple, Dict[int, list]] = {}
    for k in ks:
        for e in groups[k]["entries"]:
            label = entry_name(e, hide)
            series.setdefault((e["method"], label), {}).setdefault(k, []).extend(rows_of(e))
    shades = {}
    for method, label in series:
        shades.setdefault(method, []).append(label)
    color = {(m, l): c for m, labels in shades.items() for l, c in zip(labels, method_ramp(m, len(labels)))}
    keys = [("accuracy_consensus", f"Consensus — {title}"), ("accuracy_agent_median", "Agent médian (un agent seul)")]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), squeeze=False, sharey=True)
    for ax, (key, sub) in zip(axes[0], keys):
        for (method, label), by_k in series.items():
            xs = [k for k in ks if k in by_k]
            s = np.array([stats([r.get(key) * scale for r in by_k[k] if r.get(key) is not None]) for k in xs])
            c = color[(method, label)]
            ax.fill_between(xs, s[:, 1], s[:, 2], color=c, alpha=0.15, lw=0)
            ax.plot(xs, s[:, 0], color=c, marker="o", ms=6, mec=SURFACE, mew=1.2, lw=2, label=label)
        ref = [(k, stats([r["accuracy"] * scale for r in groups[k]["reference"]["results"]["runs"]]))
               for k in ks if groups[k].get("reference")]
        if ref:
            xs, s = [k for k, _ in ref], np.array([v for _, v in ref])
            ax.fill_between(xs, s[:, 1], s[:, 2], color=BIG_COLOR, alpha=0.08, lw=0)
            ax.plot(xs, s[:, 0], color=BIG_COLOR, ls=":", lw=2, marker="s", ms=5,
                    label="grand modèle seul (autant de paramètres que les K agents)")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("nombre d'agents K", color=INK)
        ax.set_title(sub, color=INK, loc="left", fontweight="bold")
        _style(ax)
    axes[0][0].set_ylabel("accuracy de test (%)", color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 0.92), frameon=False)
    fig.tight_layout()
    return fig


def plot_campaign(campaign, formats: Sequence[str] = ("png", "pdf")) -> Dict[tuple, Dict[str, List[str]]]:
    """
    Figures de chaque groupe (dataset, arch, K) d'une campagne, dans .../<arch>_<K>agents/figures/.
    Si la grille balaie num_agents : en plus, accuracy selon K dans results/<campagne>/<dataset>/figures/.
    """
    params = swept_params(campaign) or ["alpha"]
    out = {}
    groups = campaign_groups(campaign)
    for (dataset, arch, k), g in groups.items():
        out[(dataset, arch, k)] = plot_entries(g["entries"], g["reference"], params, os.path.join(g["dir"], "figures"),
                                               group_title(dataset, arch, k), formats)
    if len(campaign.grid.get("num_agents", [])) >= 2:
        plt = _setup_matplotlib()
        by_arch: Dict[tuple, Dict[int, dict]] = {}
        for (dataset, arch, k), g in groups.items():
            if g["entries"]:
                by_arch.setdefault((dataset, arch), {})[k] = g
        for (dataset, arch), gs in by_arch.items():
            if len(gs) < 2:
                continue
            folder = os.path.join(os.path.dirname(next(iter(gs.values()))["dir"]), "figures")
            os.makedirs(folder, exist_ok=True)
            fig = plot_vs_num_agents(gs, f"{arch} — {dataset}")
            name = f"{arch}_accuracy_vs_num_agents"
            out[(dataset, arch, "num_agents")] = {name: _save(fig, folder, name, formats)}
            plt.close(fig)
            log.info("[figures] %s -> %s", name, os.path.abspath(folder))
    return out


def plot_run_dirs(run_dirs: Sequence[str], out_dir: str, reference_dir: Optional[str] = None,
                  params: Sequence[str] = ("alpha",), formats: Sequence[str] = ("png", "pdf")):
    """Figures de dossiers donnés à la main (paramètres lus dans leur config.json)."""
    entries = [e for e in (load_entry(d) for d in run_dirs) if e is not None]
    for e in entries:
        e["point"] = {p: value_of(e, {}, p) for p in params if p != "alpha"}
    cfg = entries[0]["config"] if entries else {}
    title = f"{cfg.get('num_agents', '?')} × {cfg.get('arch', '?')} — {cfg.get('dataset', '?')}"
    return plot_entries(entries, load_reference(reference_dir), list(params), out_dir, title, formats)
