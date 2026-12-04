"""
Choix des optimiseurs par leur nom.

Tous les optimiseurs Keras sont enregistrés ici sous un nom court ; on les crée avec
choix_optimiseur("adam", learning_rate=...). Chaque agent a son propre optimiseur,
et les agents peuvent en avoir des différents :

    build_agent_optimizers(["sgd", "adam", "adamw"], num_agents=3, lr=[0.1, 1e-3, 1e-3], ...)

Ajouter un optimiseur :

    @register_optimizer("mon_sgd")
    def mon_sgd(**kwargs):
        return tf.keras.optimizers.SGD(momentum=0.95, **kwargs)
"""
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import tensorflow as tf

_OPTIMIZERS: Dict[str, Callable[..., tf.keras.optimizers.Optimizer]] = {}


def register_optimizer(name: str):
    """Décorateur : enregistre une fonction qui crée un optimiseur sous `name`."""
    def decorator(fn):
        if name in _OPTIMIZERS:
            raise ValueError(f"Optimiseur déjà enregistré : {name}")
        _OPTIMIZERS[name] = fn
        return fn
    return decorator


def available_optimizers() -> List[str]:
    return sorted(_OPTIMIZERS)


def _register_keras(name: str, class_name: str, **defaults):
    """Enregistre un optimiseur Keras ; ignoré s'il n'existe pas dans la version installée."""
    cls = getattr(tf.keras.optimizers, class_name, None)
    if cls is None:
        return
    register_optimizer(name)(lambda **kwargs: cls(**{**defaults, **kwargs}))


# SGD : momentum de Nesterov 0.9 par défaut (réglage standard ResNet / CIFAR).
# Pour le SGD sans momentum : optimizer_kwargs={"momentum": 0.0, "nesterov": False}.
_register_keras("sgd", "SGD", momentum=0.9, nesterov=True)
_register_keras("adam", "Adam")
_register_keras("adamw", "AdamW")
_register_keras("adamax", "Adamax")
_register_keras("nadam", "Nadam")
_register_keras("rmsprop", "RMSprop")
_register_keras("adagrad", "Adagrad")
_register_keras("adadelta", "Adadelta")
_register_keras("adafactor", "Adafactor")
_register_keras("ftrl", "Ftrl")
_register_keras("lion", "Lion")
_register_keras("lamb", "Lamb")
_register_keras("muon", "Muon")
_register_keras("schedule_free_adamw", "ScheduleFreeAdamW")


def choix_optimiseur(
    name: str,
    learning_rate: Union[float, tf.keras.optimizers.schedules.LearningRateSchedule, None] = None,
    weight_decay: Optional[float] = None,
    **kwargs,
) -> tf.keras.optimizers.Optimizer:
    """
    Crée un nouvel optimiseur à partir de son nom (voir available_optimizers()).

    learning_rate / weight_decay à None = valeur par défaut de Keras pour cet optimiseur.
    Les autres arguments (beta_1, momentum, clipnorm...) sont transmis à l'optimiseur.
    """
    key = name.lower()
    if key not in _OPTIMIZERS:
        raise ValueError(f"Optimiseur inconnu : {name}. Choix : {available_optimizers()}")
    if learning_rate is not None:
        kwargs["learning_rate"] = learning_rate
    if weight_decay is not None:
        kwargs["weight_decay"] = weight_decay
    return _OPTIMIZERS[key](**kwargs)


# =============================================================================
# OPTIMISEURS DES AGENTS
# =============================================================================

# Variables exclues du weight decay (motifs cherchés dans le nom de la variable) :
# paramètres de BatchNorm (gamma, beta) et biais, comme dans les recettes ResNet modernes.
DEFAULT_WD_EXCLUDE = ("gamma", "beta", "bias")


def exclude_norm_and_bias(optimizer: tf.keras.optimizers.Optimizer,
                          patterns: Sequence[str] = DEFAULT_WD_EXCLUDE) -> tf.keras.optimizers.Optimizer:
    """Exclut du weight decay les variables dont le nom contient un des motifs (avant le 1er pas)."""
    if patterns and hasattr(optimizer, "exclude_from_weight_decay"):
        optimizer.exclude_from_weight_decay(var_names=list(patterns))
    return optimizer


LR_SCHEDULES = ("step", "cosine")


class WarmupStepDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    """
    Warmup linéaire (optionnel) puis lr multiplié par `factor` à chaque frontière (en pas d'entraînement).
    Recette de DML / Wide ResNet : lr 0.1, divisé par 10 aux époques 60, 120 et 180 sur 200.
    """

    def __init__(self, lr: float, boundaries: Sequence[int], factor: float = 0.1, warmup_steps: int = 0):
        super().__init__()
        self.lr, self.boundaries, self.factor, self.warmup_steps = float(lr), [int(b) for b in boundaries], float(factor), int(warmup_steps)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        n_drops = tf.add_n([tf.cast(step >= b, tf.float32) for b in self.boundaries]) if self.boundaries else 0.0
        lr = self.lr * tf.pow(self.factor, n_drops)
        if self.warmup_steps:
            lr = tf.where(step < self.warmup_steps, self.lr * step / self.warmup_steps, lr)
        return lr

    def get_config(self):
        return {"lr": self.lr, "boundaries": self.boundaries, "factor": self.factor, "warmup_steps": self.warmup_steps}


def make_lr_schedule(lr: float, epochs: int, steps_per_epoch: int, warmup_epochs: int = 0,
                     schedule: str = "step", decay_at: Sequence[float] = (0.3, 0.6, 0.9),
                     decay_factor: float = 0.1):
    """
    schedule="cosine" : warmup linéaire puis décroissance cosinus jusqu'à 0.
    schedule="step" : warmup linéaire puis lr x decay_factor à chaque fraction decay_at de l'entraînement
    (0.3, 0.6, 0.9 sur 200 époques = époques 60, 120, 180, comme DML ; sur 50 époques : 15, 30, 45).
    """
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    if schedule == "step":
        boundaries = [round(f * epochs) * steps_per_epoch for f in decay_at]
        return WarmupStepDecay(lr, boundaries, decay_factor, warmup_steps)
    if schedule != "cosine":
        raise ValueError(f"lr_schedule inconnu : {schedule!r} (choix : {LR_SCHEDULES})")
    return tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0 if warmup_steps else lr,
        decay_steps=max(1, total_steps - warmup_steps),
        warmup_target=lr if warmup_steps else None,
        warmup_steps=warmup_steps,
    )


def _per_agent(value, num_agents: int, label: str) -> list:
    """Une valeur pour tous les agents, ou une liste avec une valeur par agent."""
    if isinstance(value, (list, tuple)):
        if len(value) != num_agents:
            raise ValueError(f"{label} : {len(value)} valeurs pour {num_agents} agents.")
        return list(value)
    return [value] * num_agents


def build_agent_optimizers(
    optimizer: Union[str, Sequence[str]],
    num_agents: int,
    *,
    lr: Union[float, Sequence[float]] = 0.1,
    weight_decay: Union[float, Sequence[float]] = 5e-4,
    epochs: int = 200,
    steps_per_epoch: int = 390,
    warmup_epochs: int = 0,
    optimizer_kwargs: Union[Dict[str, Any], Sequence[Dict[str, Any]], None] = None,
    wd_exclude: Optional[Sequence[str]] = DEFAULT_WD_EXCLUDE,
    lr_schedule: str = "step",
    lr_decay_at: Sequence[float] = (0.3, 0.6, 0.9),
    lr_decay_factor: float = 0.1,
    grad_clip_norm: Optional[float] = None,
) -> List[tf.keras.optimizers.Optimizer]:
    """
    Un optimiseur neuf par agent, chacun avec son propre schedule (warmup + cosinus ou paliers, voir make_lr_schedule).

    optimizer, lr, weight_decay et optimizer_kwargs acceptent soit une valeur commune,
    soit une liste (une valeur par agent). Le weight decay est porté par l'optimiseur,
    car le train_step du MultiAgentModel n'ajoute pas les régularisations des couches.
    wd_exclude : motifs de noms de variables sans weight decay (défaut : BatchNorm et biais) ;
    None ou () = weight decay sur toutes les variables (ancien comportement).
    grad_clip_norm : borne de la norme globale du gradient de chaque agent (global_clipnorm
    de Keras) ; None = pas de clipping.
    """
    names = _per_agent(optimizer, num_agents, "optimizer")
    lrs = _per_agent(lr, num_agents, "lr")
    wds = _per_agent(weight_decay, num_agents, "weight_decay")
    extras = _per_agent(optimizer_kwargs or {}, num_agents, "optimizer_kwargs")
    if grad_clip_norm is not None:
        extras = [{"global_clipnorm": float(grad_clip_norm), **extra} for extra in extras]
    opts = [
        choix_optimiseur(name, learning_rate=make_lr_schedule(lr_k, epochs, steps_per_epoch, warmup_epochs,
                                                                lr_schedule, lr_decay_at, lr_decay_factor),
                         weight_decay=wd_k, **extra)
        for name, lr_k, wd_k, extra in zip(names, lrs, wds, extras)
    ]
    return [exclude_norm_and_bias(opt, wd_exclude or ()) for opt in opts]
