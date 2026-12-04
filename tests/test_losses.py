"""Losses : réduction à la CE pour un agent, différence finie, registre."""
import numpy as np
import pytest
import tensorflow as tf

from collaborative_learning.core import losses as loss_lib
from conftest import TINY
from collaborative_learning.core.multiagent import LOSS_FUNCTIONS, MultiAgentModel

ALL_LOSSES = list(LOSS_FUNCTIONS)


def make_model(k=3, loss_type="global_interaction", alpha=1.0, **compile_kwargs):
    tf.keras.utils.set_random_seed(0)
    model = MultiAgentModel(k, num_classes=10, **TINY)
    model.compile("sgd", loss_type=loss_type, alpha=alpha, **compile_kwargs)
    x = tf.random.normal((16, 8, 8, 3), seed=1)
    y = tf.constant(np.random.default_rng(0).integers(0, 10, 16), tf.int32)
    model(x)
    return model, x, y


def test_five_losses_registered():
    assert set(ALL_LOSSES) >= {"leave_one_out", "global_interaction", "vote_random",
                               "majority_hard", "majority_loo"}


def test_unknown_loss_is_refused():
    model = MultiAgentModel(2, num_classes=10, **TINY)
    with pytest.raises(ValueError):
        model.compile("sgd", loss_type="pas_une_loss")


def test_single_agent_ce_matches_keras():
    model, x, y = make_model(k=1)
    probs = model(x)[:, 0]
    keras_ce = tf.keras.losses.sparse_categorical_crossentropy(y, probs)
    loss = model.compute_losses(model(x), y)[0]
    np.testing.assert_allclose(float(loss), float(tf.reduce_mean(keras_ce)), rtol=1e-5)


def test_single_agent_form_is_squared_ce():
    model, x, y = make_model(k=1, single_agent_loss="form")
    probs = model(x)[:, 0]
    ce = tf.keras.losses.sparse_categorical_crossentropy(y, probs)
    loss = model.compute_losses(model(x), y)[0]
    np.testing.assert_allclose(float(loss), float(tf.reduce_mean(ce ** 2)), rtol=1e-5)


def test_additive_form_alpha0_is_ce():
    model, x, y = make_model(k=3, alpha=0.0, form="additive")
    out = model(x)
    ce = tf.keras.losses.sparse_categorical_crossentropy(tf.tile(y[:, None], [1, 3]), out)
    expected = tf.reduce_mean(ce, axis=0)
    np.testing.assert_allclose([float(v) for v in model.compute_losses(out, y)], expected.numpy(), rtol=1e-5)


@pytest.mark.parametrize("loss_type", ["leave_one_out", "global_interaction", "global_interaction_kl", "local_interaction",
                                       "local_interaction_kl",
                                       "majority_hard"])
def test_gradient_matches_finite_difference(loss_type):
    """Gradient TensorFlow vs différence finie, par rapport aux logits."""
    rng = np.random.default_rng(1)
    logits = tf.Variable(rng.normal(size=(8, 3, 10)).astype("float32"))
    y = tf.constant(rng.integers(0, 10, 8), tf.int32)
    ctx = loss_lib.LossContext(num_agents=3, num_classes=10, alpha=2.0)

    def total():
        lo = tf.nn.log_softmax(logits, axis=-1)
        return tf.reduce_sum(loss_lib.agent_losses(loss_type, ctx, tf.exp(lo), y, lo))

    with tf.GradientTape() as tape:
        value = total()
    grad = tape.gradient(value, logits).numpy()

    eps, base = 1e-2, logits.numpy()
    for idx in [(0, 0, 0), (3, 1, 4), (7, 2, 9)]:
        plus, minus = base.copy(), base.copy()
        plus[idx] += eps
        minus[idx] -= eps
        logits.assign(plus)
        f_plus = float(total())
        logits.assign(minus)
        f_minus = float(total())
        logits.assign(base)
        fd = (f_plus - f_minus) / (2 * eps)
        assert abs(fd - grad[idx]) <= 2e-2 * max(1.0, abs(fd)), (idx, fd, grad[idx])


def test_custom_loss_can_be_registered():
    name = "test_zero_interaction"
    if name not in LOSS_FUNCTIONS:
        @loss_lib.register_loss(name)
        def _zero(ctx, outputs, log_p, raw_log_p, y):
            return tf.zeros(tf.shape(outputs)[:2])
    model, x, y = make_model(loss_type=name, alpha=5.0)
    out = model(x)
    ce = tf.keras.losses.sparse_categorical_crossentropy(tf.tile(y[:, None], [1, 3]), out)
    np.testing.assert_allclose([float(v) for v in model.compute_losses(out, y)],
                               tf.reduce_mean(ce ** 2, axis=0).numpy(), rtol=1e-5)


def _kl(p, q):
    """KL(p || q), log q borné à log(1e-7) comme toutes les CE du projet."""
    p_log_p = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    return float(np.sum(p_log_p - p * np.log(np.clip(q, 1e-7, 1.0))))


@pytest.mark.parametrize("form", ["additive", "multiplicative"])
def test_dml_matches_zhang_formula_for_two_agents(form):
    alpha = 0.7
    model, x, y = make_model(k=2, loss_type="dml", alpha=alpha, form=form)
    out = model(x).numpy().astype("float64")                      # (batch, 2, C)
    losses = [float(l) for l in model.compute_losses(model(x), y)]
    yi = y.numpy()
    for k, j in ((0, 1), (1, 0)):
        ce = -np.log(np.clip(out[np.arange(len(yi)), k, yi], 1e-7, 1.0))
        kl = np.array([_kl(out[b, j], out[b, k]) for b in range(len(yi))])
        expected = ce + alpha * kl if form == "additive" else ce * (ce + alpha * kl)
        np.testing.assert_allclose(losses[k], expected.mean(), rtol=1e-4)


def test_dml_gradient_of_agent_does_not_reach_other_agents():
    model, x, y = make_model(k=3, loss_type="dml", alpha=1.0, form="additive")
    with tf.GradientTape() as tape:
        loss_0 = model.compute_losses(model(x, training=True), y)[0]
    others = [v for a in model._agents[1:] for v in a.trainable_variables]
    grads = tape.gradient(loss_0, others)
    assert all(g is None or float(tf.reduce_max(tf.abs(g))) == 0.0 for g in grads)


@pytest.mark.parametrize("alpha", [0.0, 5.0])
def test_independent_additive_is_plain_ce_for_each_agent(alpha):
    """alpha = 0 de experiments.collaboration : chaque agent en cross-entropy classique, sans interaction."""
    model, x, y = make_model(k=3, loss_type="independent", alpha=alpha, form="additive")
    out = model(x)
    ce = tf.keras.losses.sparse_categorical_crossentropy(tf.tile(y[:, None], [1, 3]), out)
    np.testing.assert_allclose([float(v) for v in model.compute_losses(out, y)],
                               tf.reduce_mean(ce, axis=0).numpy(), rtol=1e-5)


def test_global_interaction_kl_is_ce_minus_consensus_entropy():
    """I_k(kl) = I_k(ce) - H(y^cons) : même consensus, seul le terme local change."""
    rng = np.random.default_rng(3)
    lo = tf.nn.log_softmax(tf.constant(rng.normal(size=(8, 3, 10)).astype("float32")), axis=-1)
    p = tf.exp(lo)
    y = tf.constant(rng.integers(0, 10, 8), tf.int32)
    ctx = loss_lib.LossContext(num_agents=3, num_classes=10, temperature=0.7)
    log_p = loss_lib.bounded_log_probs(p, lo)
    i_ce = loss_lib.get_loss("global_interaction")(ctx, p, log_p, lo, y).numpy()
    i_kl = loss_lib.get_loss("global_interaction_kl")(ctx, p, log_p, lo, y).numpy()
    w = loss_lib.confidence_weights(p, 0.7, lo).numpy()
    cons = np.einsum("bk,bkc->bc", w, p.numpy())
    entropy = -np.sum(cons * np.log(cons), axis=-1)
    np.testing.assert_allclose(i_kl, i_ce - entropy[:, None], rtol=1e-5, atol=1e-5)
    l_glob = -np.log(cons[np.arange(8), y.numpy()])
    kl = np.array([[_kl(cons[b], p.numpy()[b, k]) for k in range(3)] for b in range(8)])
    np.testing.assert_allclose(i_kl, kl + l_glob[:, None], rtol=1e-4, atol=1e-5)
    assert (kl >= -1e-6).all()


def test_global_interaction_kl_trains_without_nan():
    for form in ("multiplicative", "additive"):
        model, x, y = make_model(k=3, loss_type="global_interaction_kl", alpha=10.0, form=form, jit_compile=False)
        hist = model.fit(x, y, epochs=2, batch_size=8, verbose=0).history
        assert all(np.isfinite(v) for v in hist["loss"])


def test_local_interaction_is_global_without_l_glob():
    rng = np.random.default_rng(4)
    lo = tf.nn.log_softmax(tf.constant(rng.normal(size=(8, 3, 10)).astype("float32")), axis=-1)
    p = tf.exp(lo)
    y = tf.constant(rng.integers(0, 10, 8), tf.int32)
    ctx = loss_lib.LossContext(num_agents=3, num_classes=10, temperature=0.7)
    log_p = loss_lib.bounded_log_probs(p, lo)
    i_glob = loss_lib.get_loss("global_interaction")(ctx, p, log_p, lo, y).numpy()
    i_loc = loss_lib.get_loss("local_interaction")(ctx, p, log_p, lo, y).numpy()
    w = loss_lib.confidence_weights(p, 0.7, lo).numpy()
    cons = np.einsum("bk,bkc->bc", w, p.numpy())
    l_glob = -np.log(cons[np.arange(8), y.numpy()])
    np.testing.assert_allclose(i_loc, i_glob - l_glob[:, None], rtol=1e-5, atol=1e-5)


def test_local_interaction_kl_is_kl_to_consensus():
    """local_interaction_kl = KL(y^cons || y^k) = global_interaction_kl sans L_glob, et >= 0."""
    rng = np.random.default_rng(5)
    lo = tf.nn.log_softmax(tf.constant(rng.normal(size=(8, 3, 10)).astype("float32")), axis=-1)
    p = tf.exp(lo)
    y = tf.constant(rng.integers(0, 10, 8), tf.int32)
    ctx = loss_lib.LossContext(num_agents=3, num_classes=10, temperature=0.7)
    log_p = loss_lib.bounded_log_probs(p, lo)
    i_loc_kl = loss_lib.get_loss("local_interaction_kl")(ctx, p, log_p, lo, y).numpy()
    i_glob_kl = loss_lib.get_loss("global_interaction_kl")(ctx, p, log_p, lo, y).numpy()
    w = loss_lib.confidence_weights(p, 0.7, lo).numpy()
    cons = np.einsum("bk,bkc->bc", w, p.numpy())
    kl = np.array([[_kl(cons[b], p.numpy()[b, k]) for k in range(3)] for b in range(8)])
    np.testing.assert_allclose(i_loc_kl, kl, rtol=1e-4, atol=1e-5)
    l_glob = -np.log(cons[np.arange(8), y.numpy()])
    np.testing.assert_allclose(i_loc_kl, i_glob_kl - l_glob[:, None], rtol=1e-5, atol=1e-5)
    for form in ("multiplicative", "additive"):
        model, x, yy = make_model(k=3, loss_type="local_interaction_kl", alpha=10.0, form=form, jit_compile=False)
        hist = model.fit(x, yy, epochs=2, batch_size=8, verbose=0).history
        assert all(np.isfinite(v) for v in hist["loss"])
