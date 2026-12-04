"""
Socle commun des expériences : dossier de run, découpage en tâches, fusion des résultats.

Une expérience = une sous-classe de Experiment qui définit :
    tasks(cfg)                        la liste des tâches indépendantes (ex. un run = une graine)
    prepare(cfg, data)                calculs communs à toutes les tâches (ex. largeur du grand modèle)
    run_task(task, cfg, data, ctx, task_dir, verbose)   une tâche ; renvoie un dict de résultats
    merge(cfg, run_dir, tasks)        rassemble les tâches terminées dans results.json

Dossier d'un run (lancé seul : results/<expérience>/<dataset>/<variante>/ ; dans une campagne :
results/<campagne>/<dataset>/<arch>_<K>agents/<méthode>/<point>/, voir experiments/campaign.py) :

    ├── config.json             réglages, tailles des modèles, environnement (commit Git, versions)
    ├── results.json            résumé sur les runs (médiane, quantiles 5 % / 95 %) et détail par run
    ├── test_probabilities/     probabilités de test de chaque run (.npy), pour les notebooks
    ├── confidence_weights/     poids de confiance w_k par époque, au total et par classe (.npz, K agents)
    ├── tasks/<tâche>/          une tâche : result.json, test_probabilities.npy, history.csv, checkpoint/
    └── logs/                   journal de chaque processus

En local, toutes les tâches tournent l'une après l'autre. Sur le cluster, chaque tâche est
une tâche du job array (--task-index), et toutes écrivent dans le même dossier. Une tâche
déjà terminée est sautée ; une tâche interrompue reprend à sa dernière époque.

Depuis Python (c'est ce que fait une campagne) :
    Collaboration().execute(cfg, run_dir, task_index=3)
"""
import argparse
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import tensorflow as tf

from collaborative_learning.data import download_dataset, load_dataset
from collaborative_learning.evaluation.reporting import write_json
from collaborative_learning.training.runner import cleanup
from collaborative_learning.utils.config import (add_config_arguments, config_from_dict, environment_info, load_config,
                              overrides_from_args)
from collaborative_learning.utils.device import configure_device, default_device
from collaborative_learning.utils.log import setup_logging

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
log = logging.getLogger("collaborative_learning")

TASKS_DIR = "tasks"                          # un sous-dossier par tâche
PROBA_DIR = "test_probabilities"             # probabilités de test rassemblées, une par run
PROBA_FILE = "test_probabilities.npy"        # probabilités de test d'une tâche
CONFIDENCE_DIR = "confidence_weights"        # poids de confiance w_k par époque et par classe, un .npz par run
CONFIDENCE_FILE = "confidence_weights.npz"   # poids de confiance d'une tâche
# anciens noms d'expériences (avant le 2026-11-14) : un dossier déplacé sous results/ reste lisible
LEGACY_EXPERIMENT_NAMES = {"best_hyperparams": "hyperparameter_search"}


# Un run est « effondré » si chacun de ses agents est un prédicteur dégénéré : il prédit presque
# toujours la même classe (>= COLLAPSE_SHARE des exemples de test) et son accuracy reste au niveau
# du hasard (<= COLLAPSE_FACTOR / nombre de classes). Loss finie, mais rien appris.
COLLAPSE_FACTOR = 1.5
COLLAPSE_SHARE = 0.9


def run_status(probabilities, accuracies, num_classes: int) -> str:
    """
    "ok" ou "collapsed". probabilities : (N, K, C) ou (N, C) ; accuracies : une par agent.
    """
    import numpy as np
    probs = np.asarray(probabilities)
    probs = probs[:, None, :] if probs.ndim == 2 else probs
    for k, acc in enumerate(accuracies):
        preds = probs[:, k, :].argmax(-1)
        share = np.bincount(preds, minlength=num_classes).max() / max(1, len(preds))
        if acc > COLLAPSE_FACTOR / num_classes or share < COLLAPSE_SHARE:
            return "ok"
    return "collapsed"


def copy_atomic(src: str, dst: str) -> None:
    """Copie src vers dst ; plusieurs tâches peuvent copier le même fichier en même temps."""
    if not os.path.exists(src):
        return
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        return   # déjà à jour
    tmp = f"{dst}.{os.getpid()}.tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def normalize_flags(argv: List[str]) -> List[str]:
    """--n_runs, --batch_size... acceptés comme --n-runs, --batch-size (les deux écritures marchent)."""
    out = []
    for a in argv:
        if a.startswith("--"):
            name, eq, value = a.partition("=")
            a = name.replace("_", "-") + eq + value
        out.append(a)
    return out


@dataclass
class Task:
    """Une unité de travail indépendante (un run, une valeur de alpha, un worker de recherche...)."""
    id: str                                   # nom du dossier tasks/<id>
    params: Dict[str, Any] = field(default_factory=dict)


class Experiment:
    NAME = "experiment"
    CONFIG_CLS = None
    DESCRIPTION = ""
    WRITES_TASK_DIR = True     # False : les tâches n'écrivent pas dans tasks/ (ex. workers Optuna)

    # --- à définir dans chaque expérience ------------------------------------
    def tasks(self, cfg) -> List[Task]:
        raise NotImplementedError

    def prepare(self, cfg, data) -> Dict[str, Any]:
        """Infos communes aux tâches, enregistrées dans config.json."""
        return {}

    def run_task(self, task: Task, cfg, data, ctx: Dict[str, Any], task_dir: str, verbose: int) -> Dict[str, Any]:
        raise NotImplementedError

    def merge(self, cfg, run_dir: str, tasks: Dict[str, Dict[str, Any]]) -> None:
        raise NotImplementedError

    def is_done(self, task_dir: str) -> bool:
        return os.path.exists(os.path.join(task_dir, "result.json"))

    # --- ligne de commande ---------------------------------------------------
    def parse_args(self, argv=None):
        p = argparse.ArgumentParser(description=self.DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("--config", help=f"Fichier de config YAML ou JSON (défaut : configs/{self.NAME}.yaml).")
        p.add_argument("--run-dir", metavar="DOSSIER",
                       help="Dossier du run (défaut : <out_dir>/<expérience>/<dataset>/<variante>).")
        p.add_argument("--task-index", type=int, metavar="I",
                       help="N'exécute que la tâche I (job array SLURM : $SLURM_ARRAY_TASK_ID).")
        p.add_argument("--list-tasks", action="store_true",
                       help="Affiche « TASKS <nombre> <dossier> » puis s'arrête .")
        p.add_argument("--merge-only", action="store_true", help="Rassemble les tâches terminées, sans rien entraîner.")
        p.add_argument("--cpu", action="store_true", help="Force le CPU même si un GPU est disponible.")
        p.add_argument("--verbose", type=int, default=2)
        add_config_arguments(p, self.CONFIG_CLS)
        return p.parse_args(normalize_flags(sys.argv[1:] if argv is None else argv))

    def load_config(self, args):
        path = args.config or os.path.join(ROOT, "configs", f"{self.NAME}.yaml")
        if not args.config and not os.path.exists(path):
            path = None
        return load_config(self.CONFIG_CLS, path, overrides_from_args(args, self.CONFIG_CLS)), path

    # --- dossier de run ------------------------------------------------------
    @staticmethod
    def check_run_dir(cfg, run_dir: str) -> None:
        """Refuse de mélanger deux expériences différentes dans le même dossier."""
        path = os.path.join(run_dir, "config.json")
        if not os.path.exists(path):
            return
        with open(path) as f:
            saved = json.load(f)
        if "experiment" in saved:
            saved["experiment"] = LEGACY_EXPERIMENT_NAMES.get(saved["experiment"], saved["experiment"])
        if "lr" in saved and "lr_schedule" not in saved:
            saved["lr_schedule"] = "cosine"     # dossiers d'avant le 2026-12-02 : seul schedule possible
        current = cfg.signature()
        diffs = [f"{k} : {saved[k]!r} (dossier) -> {v!r} (maintenant)"
                 for k, v in current.items() if k in saved and saved[k] != v]
        if diffs:
            raise SystemExit(
                f"Le dossier {run_dir} contient déjà une expérience avec d'autres réglages :\n  - "
                + "\n  - ".join(diffs)
                + "\nPour lancer cette variante à part, ajoute un suffixe : --tag <nom> "
                  "(ou \"tag\" dans la config), ou choisis un autre --run-dir.")

    @staticmethod
    def write_config(cfg, run_dir: str, **extra) -> None:
        """
        config.json : réglages actuels ; n_runs / alphas étendus si le dossier en avait plus, et infos
        des lancements précédents gardées (ex. taille du grand modèle).
        """
        path = os.path.join(run_dir, "config.json")
        payload = {**cfg.to_dict(), **extra}
        if os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)
            payload = {**{k: v for k, v in saved.items() if k not in payload}, **payload}
            if isinstance(saved.get("n_runs"), int):
                payload["n_runs"] = max(saved["n_runs"], payload.get("n_runs") or 0)
            if isinstance(saved.get("alphas"), list) and "alphas" in payload:
                payload["alphas"] = sorted(set(map(float, saved["alphas"])) | set(map(float, payload["alphas"])))
        write_json(path, payload)

    @staticmethod
    def read_finished_tasks(run_dir: str) -> Dict[str, Dict[str, Any]]:
        """Résultats (result.json) des tâches terminées, par identifiant de tâche."""
        done = {}
        tasks_dir = os.path.join(run_dir, TASKS_DIR)
        if not os.path.isdir(tasks_dir):
            return done
        for name in sorted(os.listdir(tasks_dir)):
            path = os.path.join(tasks_dir, name, "result.json")
            if os.path.exists(path):
                with open(path) as f:
                    done[name] = json.load(f)
        return done

    # --- exécution -----------------------------------------------------------
    def main(self, argv=None):
        args = self.parse_args(argv)
        cfg, path = self.load_config(args)
        self.execute(cfg, args.run_dir or cfg.run_dir(), task_index=args.task_index, merge_only=args.merge_only,
                     list_tasks=args.list_tasks, cpu=args.cpu, verbose=args.verbose, config_path=path)

    def execute(self, cfg, run_dir: str, *, task_index: Optional[int] = None, merge_only: bool = False,
                list_tasks: bool = False, cpu: bool = False, verbose: int = 2, config_path: Optional[str] = None):
        """Exécute une tâche (task_index), toutes les tâches, ou seulement la fusion, dans run_dir."""
        path = config_path
        tasks = self.tasks(cfg)
        self.run_dir = run_dir

        if list_tasks:
            # avant de soumettre (nœud de connexion) : réglages compatibles avec le dossier, et
            # données téléchargées une fois (les nœuds de calcul n'ont souvent pas Internet)
            self.check_run_dir(cfg, run_dir)
            download_dataset(cfg.dataset)
            print(f"TASKS {len(tasks)} {run_dir}")
            return

        saved_path = os.path.join(run_dir, "config.json")
        if merge_only and not os.path.exists(saved_path):
            log.info("Rien à fusionner dans %s (aucune tâche lancée).", run_dir)
            return
        if merge_only:
            # fusion : réglages enregistrés dans le dossier (pas besoin de redonner les mêmes options)
            with open(saved_path) as f:
                cfg = config_from_dict(self.CONFIG_CLS, json.load(f), strict=False).validate()
            path = saved_path
            tasks = self.tasks(cfg)
        log.info("[config] %s", os.path.abspath(path) if path else "aucun fichier, valeurs par défaut")
        self.check_run_dir(cfg, run_dir)
        os.makedirs(run_dir, exist_ok=True)
        tag = "merge" if merge_only else ("all" if task_index is None else f"task_{task_index:03d}")
        setup_logging(os.path.join(run_dir, "logs"), filename=f"{tag}.txt")
        log.info("[run] %s | %d tâche(s)", os.path.abspath(run_dir), len(tasks))

        if merge_only:
            self._merge(cfg, run_dir)
            return

        if task_index is not None:
            if not 0 <= task_index < len(tasks):
                log.info("Tâche %d hors de la liste (%d tâches) : rien à faire.", task_index, len(tasks))
                return
            selected = [tasks[task_index]]
        else:
            selected = tasks
        todo = [t for t in selected if not self.is_done(os.path.join(run_dir, TASKS_DIR, t.id))]
        if not todo:
            log.info("Tout est déjà terminé.")
            self._merge(cfg, run_dir)
            return

        device = configure_device(force_cpu=cpu, precision=cfg.precision)
        data = load_dataset(cfg.dataset, val_size=cfg.val_size, seed=0)
        if cfg.train_subset:
            data["x_train"] = data["x_train"][:cfg.train_subset]
            data["y_train"] = data["y_train"][:cfg.train_subset]
        ctx = self.prepare(cfg, data)
        self.write_config(cfg, run_dir, **ctx, device=device, environment=environment_info(device))

        with tf.device(default_device()):
            for task in todo:
                task_dir = os.path.join(run_dir, TASKS_DIR, task.id)
                if self.WRITES_TASK_DIR:
                    os.makedirs(task_dir, exist_ok=True)
                log.info("=== tâche %s %s ===", task.id, json.dumps(task.params))
                t0 = time.time()
                result = self.run_task(task, cfg, data, ctx, task_dir, verbose)
                cleanup()  # libère les modèles (sinon la RAM grossit à chaque tâche)
                if result is not None:
                    write_json(os.path.join(task_dir, "result.json"),
                               {"task": task.id, **task.params, **result, "task_time_s": time.time() - t0})
                self._merge(cfg, run_dir)   # résultats à jour après chaque tâche
        log.info("Résultats : %s", run_dir)

    def _merge(self, cfg, run_dir: str) -> None:
        try:
            self.merge(cfg, run_dir, self.read_finished_tasks(run_dir))
        except Exception:  # une fusion ratée ne doit pas faire échouer la tâche : le job de fusion refera le travail
            log.exception("Fusion des résultats impossible pour l'instant")
