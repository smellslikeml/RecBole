# -*- coding: utf-8 -*-
# @Time   : 2025/12/28
# @Author : Remyx AI
# @Email  : remyx-ai@users.noreply.github.com

"""
Test the ChebyCF model: numeric parity against the reference ChebyCF filter
formulation (https://github.com/chanwoo0806/ChebyCF), coefficient sanity,
RecBole wiring and predict / save-load roundtrip.
"""

import math
import os
import shutil
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds

from recbole.config import Config
from recbole.data import create_dataset
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.general_recommender.chebycf import ChebyCF
from recbole.utils import get_model


# --------------------------------------------------------------------------
# Reference formulation, transcribed from ChebyCF (src/module.py + src/model.py)
# --------------------------------------------------------------------------
def get_norm_inter(inter):
    user_degree = np.array(inter.sum(axis=1)).flatten()  # Du
    item_degree = np.array(inter.sum(axis=0)).flatten()  # Di
    user_d_inv_sqrt = np.power(user_degree.clip(min=1), -0.5)
    item_d_inv_sqrt = np.power(item_degree.clip(min=1), -0.5)
    user_d_inv_sqrt[user_degree == 0] = 0
    item_d_inv_sqrt[item_degree == 0] = 0
    user_d_inv_sqrt = sp.diags(user_d_inv_sqrt)  # Du^(-0.5)
    item_d_inv_sqrt = sp.diags(item_d_inv_sqrt)  # Di^(-0.5)
    return (user_d_inv_sqrt @ inter @ item_d_inv_sqrt).tocoo()  # R_tilde


class RefLaplacian:
    def __init__(self, inter):
        self.norm_inter = get_norm_inter(inter)

    def __mul__(self, x):
        # L_tilde x = R_tilde^T (R_tilde x) * (-2) + x
        y = torch.from_numpy(np.asarray(self.norm_inter @ x.numpy(), dtype=np.float32))
        y = torch.from_numpy(
            np.asarray(self.norm_inter.T @ y.numpy(), dtype=np.float32)
        ) * (-2)
        y += x
        return y


class RefChebyFilter:
    def __init__(self, order, flatness):
        self.order = order
        self.flatness = flatness

    def plateau(self):
        x = torch.arange(self.order + 1)
        x = torch.cos((self.order - x) / self.order * math.pi).round(decimals=3)
        output = torch.zeros_like(x)
        output[x < 0] = (-x[x < 0]).pow(self.flatness) * 0.5 + 0.5
        output[x >= 0] = (x[x >= 0]).pow(self.flatness) * (-0.5) + 0.5
        return output.round(decimals=3)

    def cheby(self, x, init):
        output = [init, x * init]
        for _ in range(2, self.order + 1):
            output.append(x * output[-1] * 2 - output[-2])
        return torch.stack(output)

    def fit(self, inter):
        self.laplacian = RefLaplacian(inter)
        cheby_nodes = torch.arange(1, (self.order + 1) + 1)
        cheby_nodes = torch.cos(
            ((self.order + 1) + 0.5 - cheby_nodes) / (self.order + 1) * math.pi
        )
        target = self.plateau()
        coeffs = self.cheby(x=cheby_nodes, init=target).sum(dim=1) * (
            2 / (self.order + 1)
        )
        coeffs[0] /= 2
        self.coeffs = coeffs

    def forward(self, signal):
        signal = signal.T
        bases = self.cheby(x=self.laplacian, init=signal)
        return torch.einsum("K,KNB->BN", self.coeffs, bases)


class RefIdealFilter:
    def __init__(self, threshold, weight):
        self.threshold = threshold
        self.weight = weight

    def fit(self, inter):
        norm_inter = get_norm_inter(inter)
        _, _, vt = svds(norm_inter, which="LM", k=self.threshold)
        self.ideal_pass = torch.tensor(vt.T.copy())

    def forward(self, signal):
        return signal @ self.ideal_pass @ self.ideal_pass.T * self.weight


class RefDegreeNorm:
    def __init__(self, power):
        self.power = power

    def fit(self, inter):
        item_degree = torch.tensor(np.array(inter.sum(axis=0)).flatten())
        zero_mask = item_degree == 0
        pre_norm = item_degree.clamp(min=1).pow(-self.power)
        post_norm = item_degree.clamp(min=1).pow(self.power)
        pre_norm[zero_mask], post_norm[zero_mask] = 0, 0
        self.pre_normalize, self.post_normalize = pre_norm, post_norm

    def forward_pre(self, signal):
        return signal * self.pre_normalize

    def forward_post(self, signal):
        return signal * self.post_normalize


class RefChebyCF:
    r"""Reference composition: ``cheby(norm_pre(s)) + ideal(norm_pre(s))`` then
    ``norm_post``."""

    def __init__(self, K, phi, eta, alpha, beta):
        self.cheby = RefChebyFilter(K, phi)
        self.ideal = RefIdealFilter(eta, alpha) if eta > 0 and alpha > 0 else None
        self.norm = RefDegreeNorm(beta) if beta > 0 else None

    def fit(self, inter):
        self.cheby.fit(inter)
        if self.ideal:
            self.ideal.fit(inter)
        if self.norm:
            self.norm.fit(inter)

    def forward(self, signal):
        if self.norm:
            signal = self.norm.forward_pre(signal)
        output = self.cheby.forward(signal)
        if self.ideal:
            output += self.ideal.forward(signal)
        if self.norm:
            output = self.norm.forward_post(output)
        return output


def build_synthetic_inter(n_users=40, n_items=25, inter_per_user=8, seed=2024):
    r"""Build a synthetic user-item interaction list with a fixed seed."""
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for u in range(n_users):
        for _ in rng.choice(n_items, size=inter_per_user, replace=False):
            rows.append(u)
            cols.append(int(_))
    rows = np.array(rows)
    cols = np.array(cols)
    # make sure every item has at least one interaction
    for i in set(range(n_items)) - set(cols.tolist()):
        rows = np.append(rows, rng.integers(n_users))
        cols = np.append(cols, i)
    return rows, cols


class TestChebyCF(unittest.TestCase):
    n_users, n_items = 40, 25

    @classmethod
    def setUpClass(cls):
        cls.data_root = tempfile.mkdtemp(prefix="chebycf_test_")
        data_dir = os.path.join(cls.data_root, "synthetic")
        os.makedirs(data_dir)
        rows, cols = build_synthetic_inter(cls.n_users, cls.n_items)
        with open(os.path.join(data_dir, "synthetic.inter"), "w") as f:
            f.write("user_id:token\titem_id:token\n")
            for u, i in zip(rows, cols):
                f.write(f"{u}\t{i}\n")

        cls.base_config_dict = {
            "dataset": "synthetic",
            "data_path": cls.data_root,
            "load_col": {"inter": ["user_id", "item_id"]},
            "state": "ERROR",
            "epochs": 1,
        }
        config = Config(model="ChebyCF", config_dict=cls.base_config_dict)
        cls.dataset = create_dataset(config)
        cls.inter = cls.dataset.inter_matrix(form="csr").astype(np.float32)
        cls.signal = torch.from_numpy(cls.inter.toarray()).float()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.data_root)

    def build_model(self, **overrides):
        config_dict = {**self.base_config_dict, **overrides}
        config = Config(model="ChebyCF", config_dict=config_dict)
        model = ChebyCF(config, self.dataset)
        return model

    def full_scores(self, model):
        user_ids = torch.arange(self.dataset.num("user_id"))
        with torch.no_grad():
            return model.full_sort_predict({"user_id": user_ids}).cpu()

    def assert_parity(self, K, phi, eta, alpha, beta):
        reference = RefChebyCF(K, phi, eta, alpha, beta)
        reference.fit(self.inter)
        model = self.build_model(K=K, phi=phi, eta=eta, alpha=alpha, beta=beta)
        self.assertIsInstance(model, GeneralRecommender)
        got = self.full_scores(model)
        expected = reference.forward(self.signal)
        self.assertTrue(torch.isfinite(got).all())
        self.assertEqual(
            got.shape, (self.dataset.num("user_id"), self.dataset.num("item_id"))
        )
        self.assertLessEqual(
            (got - expected).abs().max().item(),
            1e-4,
            f"parity failed for K={K} eta={eta} beta={beta}",
        )

    def test_model_resolution(self):
        self.assertIs(get_model("ChebyCF"), ChebyCF)

    def test_config_yaml_defaults_and_overrides(self):
        config = Config(
            model="ChebyCF", dataset="synthetic", config_dict=self.base_config_dict
        )
        self.assertEqual(config["K"], 8)
        self.assertEqual(config["phi"], 10)
        self.assertEqual(config["eta"], 512)
        self.assertEqual(config["alpha"], 0.2)
        self.assertEqual(config["beta"], 0.0)
        self.assertIsNone(config["svd_random_state"])

        # hyperparameter overrides propagate and change the outputs
        model_k8 = self.build_model(eta=0, alpha=0.0)
        model_k2 = self.build_model(K=2, eta=0, alpha=0.0)
        self.assertEqual(model_k8.order, 8)
        self.assertEqual(model_k2.order, 2)
        self.assertFalse(
            torch.allclose(
                self.full_scores(model_k8), self.full_scores(model_k2), atol=1e-4
            )
        )

    def test_parity_cheby_only(self):
        self.assert_parity(K=8, phi=10, eta=0, alpha=0.0, beta=0.0)

    def test_parity_cheby_ideal(self):
        # eta must be smaller than the number of items of the synthetic matrix
        self.assert_parity(K=8, phi=10, eta=3, alpha=0.2, beta=0.0)

    def test_parity_full_composition(self):
        self.assert_parity(K=8, phi=10, eta=3, alpha=0.2, beta=0.5)

    def test_coefficients_sanity(self):
        model = self.build_model()
        target = model._plateau()
        # the plateau target is 0.5 at the node closest to the passband edge
        self.assertAlmostEqual(target[4].item(), 0.5, places=3)
        self.assertTrue(torch.isfinite(model.coeffs).all())
        self.assertEqual(model.coeffs.shape, (model.order + 1,))

    def test_order_zero_degenerates_to_scaled_identity(self):
        model = self.build_model(K=0, eta=0, alpha=0.0)
        self.assertTrue(torch.isfinite(model.coeffs).all())
        got = self.full_scores(model)
        self.assertLessEqual(
            (got - model.coeffs[0].item() * self.signal).abs().max().item(), 1e-5
        )

    def test_predict_and_full_sort_predict(self):
        model = self.build_model(eta=3, alpha=0.2)
        users = torch.tensor([0, 1, 2])
        items = torch.tensor([0, 3, 7])

        scores = model.predict({"user_id": users, "item_id": items})
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(torch.isfinite(scores).all())

        full_scores = self.full_scores(model)
        self.assertEqual(
            full_scores.shape,
            (self.dataset.num("user_id"), self.dataset.num("item_id")),
        )
        self.assertTrue(torch.isfinite(full_scores).all())

        # interacted items score above held-out items
        user = 2
        held_out = np.where(self.inter[user].toarray().flatten() == 0)[0]
        self.assertGreater(
            full_scores[user, user].item(), full_scores[user, held_out[0]].item()
        )

    def test_other_parameter_roundtrip(self):
        model = self.build_model(eta=3, alpha=0.2, beta=0.5)
        users = torch.arange(self.dataset.num("user_id"))
        original = self.full_scores(model)

        other_parameter = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in model.other_parameter().items()
        }
        # the precomputed buffers are all covered by other_parameter_name
        self.assertCountEqual(
            model.other_parameter_name,
            [
                "coeffs",
                "norm_inter",
                "norm_inter_t",
                "ideal_pass",
                "pre_normalize",
                "post_normalize",
                "interaction_matrix",
            ],
        )
        reloaded = self.build_model(eta=3, alpha=0.2, beta=0.5)
        reloaded.load_other_parameter(other_parameter)
        self.assertLessEqual(
            (self.full_scores(reloaded) - original).abs().max().item(), 1e-6
        )


if __name__ == "__main__":
    unittest.main()
