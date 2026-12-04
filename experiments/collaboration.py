"""
Expérience « collaboration » : K agents entraînés ensemble.

Les K agents (même architecture) sont entraînés avec la loss multi-agents
(par défaut L_k * (L_k + alpha * I_k)) pour chaque valeur de alpha de la liste `alphas` :
    - une seule valeur (--alphas 1) : un run simple ;
    - plusieurs valeurs (--alphas 0 1 10) : un balayage de alpha ;
    - alpha = 0 : agents indépendants : chaque agent est entraîné seul en cross-entropy classique
      (loss "independent", forme additive), avec le même consensus simplicial que les autres méthodes ;
    - alpha > 0 : la loss, la forme et la stratégie de la config (par défaut global_interaction,
      multiplicative, simplicial).

Le grand modèle seul (même nombre de paramètres que les K agents) est une expérience à part :
experiments/reference.py. Pour plusieurs méthodes, alphas, lr... et le grand modèle d'un coup,
utiliser une campagne (experiments/campaign.py, configs/campaigns/).

Tâches indépendantes (une par dossier tasks/<tâche>/), pour chaque graine 0 à n_runs - 1 :
    alpha<alpha>_seed<graine>     les K agents pour cet alpha
Relancer avec plus d'alphas ou plus de runs ajoute les tâches manquantes au même dossier.

Exemples (depuis la racine du dépôt) :
    python -m experiments.collaboration                                    # configs/collaboration.yaml
    python -m experiments.collaboration --dataset fashion_mnist --alphas 1 --num-agents 3 --n-runs 5
    python -m experiments.collaboration --config configs/methods/dml.yaml --alphas 0 1
    python -m experiments.collaboration --cpu --train-subset 2000 --epochs 1 --alphas 1 --n-runs 1   # test rapide

Poids de confiance w_k (confidence_weights: true, défaut) : à chaque époque, sur toute la validation
(et le train si confidence_on_train), au total et par classe -> confidence_weights/<tâche>.npz.

Runs ratés : un run dont la loss devient NaN/inf (divergé) ou dont tous les agents restent au
niveau du hasard en prédisant presque toujours la même classe (effondré) est marqué (status) et gardé à
part (failed_runs de results.json) : il est exclu des médianes et compté (n_diverged, n_collapsed).
Il compte comme terminé : il n'est pas relancé (le relancer redonnerait le même résultat).

Sorties : results/collaboration/<dataset>/<arch>_<K>agents/<méthode>[_<tag>]/ (voir experiments/common.py).
"""
import json
import os

import numpy as np

from collaborative_learning.evaluation.metrics import disagreement
from collaborative_learning.evaluation.reporting import print_sweep_table, summary_by_alpha, write_json
from collaborative_learning.training.runner import count_trainable_params, run_multi_experiment
from collaborative_learning.utils.config import CollaborationConfig
from experiments.common import CONFIDENCE_DIR, run_status, CONFIDENCE_FILE, PROBA_DIR, PROBA_FILE, TASKS_DIR, Experiment, Task, copy_atomic, log


class Collaboration(Experiment):
    NAME = "collaboration"
    CONFIG_CLS = CollaborationConfig
    DESCRIPTION = __doc__

    def tasks(self, cfg):
        tasks = []
        for run, seed in enumerate(cfg.seeds):
            for alpha in cfg.alphas:
                tasks.append(Task(f"alpha{float(alpha):g}_seed{seed}", {"alpha": float(alpha), "run": run, "seed": seed}))
        return tasks

    def prepare(self, cfg, data):
        shape, num_classes = data["input_shape"], data["num_classes"]
        sizes = {a: count_trainable_params(a, shape, num_classes) for a in dict.fromkeys(cfg.agent_archs)}
        for a, n in sizes.items():
            log.info("[taille] %s : %s param. par agent", a, f"{n:,}")
        params = [sizes[a] for a in cfg.agent_archs]
        params = params[0] if len(sizes) == 1 else params      # liste par agent si hétérogènes
        for a in cfg.alphas:
            s = cfg.setup_for(a)
            log.info("[alpha = %g] loss %s (%s), consensus %s", a, s["loss_type"], s["loss_form"], s["strategy"])
        return {"agent_params": params}

    def run_task(self, task, cfg, data, ctx, task_dir, verbose):
        seed = task.params["seed"]
        paths = dict(checkpoint_dir=os.path.join(task_dir, "checkpoint"),
                     csv_log=os.path.join(task_dir, "history.csv"),
                     confidence_file=os.path.join(task_dir, CONFIDENCE_FILE))
        alpha = task.params["alpha"]
        setup = cfg.setup_for(alpha)          # alpha = 0 : independent (CE) + simplicial
        strategy = setup["strategy"]
        log.info("alpha = %g | %d agents %s (%s %s + %s) | graine %d", alpha, cfg.num_agents, cfg.arch,
                 setup["loss_type"], setup["loss_form"], strategy, seed)
        train = {**cfg.train_kwargs(verbose), "form": setup["loss_form"]}
        res = run_multi_experiment(
            data, archs=cfg.agent_archs, num_agents=cfg.num_agents, seed=seed,
            loss_type=setup["loss_type"], strategy=strategy, alpha=alpha, temperature=cfg.temperature,
            per_agent_views=cfg.per_agent_views,
            confidence_weights=cfg.confidence_weights, confidence_on_train=cfg.confidence_on_train,
            optimizer=cfg.optimizer, lr=cfg.lr, optimizer_kwargs=cfg.optimizer_kwargs,
            **paths, **train,
        )
        head = {"loss_type": setup["loss_type"], "loss_form": setup["loss_form"], "strategy": strategy}
        if res["diverged"]:
            return {**head, "status": "diverged", "diverged_epoch": res["diverged_epoch"], "history": res["history"]}
        probs = res.pop("test_probabilities")
        np.save(os.path.join(task_dir, PROBA_FILE), probs)
        accs = res["accuracy_agents"]
        return {
            **head,
            "status": run_status(probs, accs, data["num_classes"]),
            "accuracy_consensus": res["accuracy_consensus"],
            "accuracy_mean_ensemble": res["accuracy_mean_ensemble"],
            "accuracy_agents": accs,
            "accuracy_agent_median": float(np.median(accs)),
            "accuracy_agent_best": float(np.max(accs)),
            "nll_consensus": res["nll_consensus"],     # None pour un consensus à labels durs (majority, vote)
            "ece_consensus": res["ece_consensus"],
            "nll_agents": res["nll_agents"],
            "ece_agents": res["ece_agents"],
            "disagreement": disagreement(probs),
            "evaluated_on": res["evaluated_on"],
            "best_epoch": res["best_epoch"],
            "history": res["history"],
        }

    def merge(self, cfg, run_dir, tasks):
        if not tasks:
            log.info("Aucune tâche terminée pour l'instant.")
            return
        proba_dir = os.path.join(run_dir, PROBA_DIR)
        os.makedirs(proba_dir, exist_ok=True)
        for task_id in tasks:     # alpha<a>_seed<s>.npy (pas de fichier pour un run divergé)
            if os.path.exists(os.path.join(run_dir, TASKS_DIR, task_id, PROBA_FILE)):
                copy_atomic(os.path.join(run_dir, TASKS_DIR, task_id, PROBA_FILE), os.path.join(proba_dir, f"{task_id}.npy"))
        weights = [t for t in tasks if os.path.exists(os.path.join(run_dir, TASKS_DIR, t, CONFIDENCE_FILE))]
        if weights:               # poids de confiance par époque et par classe : confidence_weights/alpha<a>_seed<s>.npz
            os.makedirs(os.path.join(run_dir, CONFIDENCE_DIR), exist_ok=True)
            for task_id in weights:
                copy_atomic(os.path.join(run_dir, TASKS_DIR, task_id, CONFIDENCE_FILE),
                            os.path.join(run_dir, CONFIDENCE_DIR, f"{task_id}.npz"))

        drop = ("task", "task_time_s", "model")
        all_runs = sorted(({k: v for k, v in t.items() if k not in drop} for t in tasks.values() if "alpha" in t),
                          key=lambda r: (r["run"], r["alpha"]))
        runs = [r for r in all_runs if r.get("status", "ok") == "ok"]
        failed = [r for r in all_runs if r.get("status", "ok") != "ok"]
        for r in failed:
            log.warning("[run raté] alpha = %g, graine %d : %s%s", r["alpha"], r["seed"], r["status"],
                        f" (époque {r['diverged_epoch']})" if r.get("diverged_epoch") else "")
        with open(os.path.join(run_dir, "config.json")) as f:
            saved = json.load(f)
        summary = summary_by_alpha(all_runs) if all_runs else {}
        out = {"experiment": self.NAME, "method": cfg.method_name, "summary": summary, "runs": runs,
               "failed_runs": failed,
               "agent_params": saved.get("agent_params"),
               "train_time_s": sum(t.get("task_time_s", 0.0) for t in tasks.values())}   # somme des tâches
        write_json(os.path.join(run_dir, "results.json"), out)
        if summary:
            print_sweep_table(summary, cfg.num_agents, cfg.arch, cfg.method_name)


if __name__ == "__main__":
    Collaboration().main()
