r"""
ChebyCF
################################################
Reference:
    Chanwoo Kim et al. "Graph Spectral Filtering with Chebyshev Interpolation for Recommendation" in SIGIR 2025.

Reference code:
    https://github.com/chanwoo0806/ChebyCF
"""

import math

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.utils import InputType, ModelType


class ChebyCF(GeneralRecommender):
    r"""ChebyCF is a parameter-free graph spectral filtering model for collaborative
    filtering. It interpolates a flexible plateau-shaped graph filter with a Chebyshev
    polynomial of order :math:`K`, applied on the shifted Laplacian
    :math:`\tilde{L} = -2\tilde{R}^{\top}\tilde{R} + I` of the normalized interaction
    matrix :math:`\tilde{R} = D_u^{-1/2} R D_i^{-1/2}`. An ideal-pass filter term
    (truncated SVD basis) and an item-degree normalization can be added on top.

    Like other traditional models in RecBole (e.g. EASE), it is fit once from the
    interaction matrix and has no trainable parameters.
    """

    input_type = InputType.POINTWISE
    type = ModelType.TRADITIONAL

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        # load parameters info
        self.order = config["K"]
        self.flatness = config["phi"]
        self.threshold = config["eta"]
        self.weight = config["alpha"]
        self.power = config["beta"]
        self.svd_random_state = config["svd_random_state"]

        # need at least one param
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

        inter = dataset.inter_matrix(form="csr").astype(np.float32)
        self.interaction_matrix = inter

        # fit once from the interaction matrix (no training)
        self._fit_cheby_filter(inter)
        self._fit_ideal_filter(inter)
        self._fit_degree_norm(inter)

        self.other_parameter_name = [
            "coeffs",
            "norm_inter",
            "norm_inter_t",
            "ideal_pass",
            "pre_normalize",
            "post_normalize",
            "interaction_matrix",
        ]

    def _get_norm_inter(self, inter):
        r"""Return :math:`\tilde{R} = D_u^{-1/2} R D_i^{-1/2}` as a scipy COO matrix.

        Degrees are clipped at 1 before being inverted and zero-degree rows/columns
        are zeroed out.
        """
        user_degree = np.array(inter.sum(axis=1)).flatten()  # Du
        item_degree = np.array(inter.sum(axis=0)).flatten()  # Di
        user_d_inv_sqrt = np.power(user_degree.clip(min=1), -0.5)
        item_d_inv_sqrt = np.power(item_degree.clip(min=1), -0.5)
        user_d_inv_sqrt[user_degree == 0] = 0
        item_d_inv_sqrt[item_degree == 0] = 0
        user_d_inv_sqrt = sp.diags(user_d_inv_sqrt)  # Du^(-0.5)
        item_d_inv_sqrt = sp.diags(item_d_inv_sqrt)  # Di^(-0.5)
        norm_inter = (user_d_inv_sqrt @ inter @ item_d_inv_sqrt).tocoo()
        return norm_inter

    def _sparse_coo_tensor(self, mat):
        r"""Convert a scipy COO matrix into a coalesced torch sparse COO tensor."""
        indices = torch.from_numpy(np.vstack([mat.row, mat.col])).long()
        values = torch.from_numpy(mat.data.astype(np.float32))
        tensor = torch.sparse_coo_tensor(
            indices=indices, values=values, size=mat.shape
        ).coalesce()
        return tensor.to(self.device)

    def _apply_laplacian(self, x):
        r"""Apply the shifted Laplacian to ``x`` (items x batch):

        .. math::
            \tilde{L} x = -2 \tilde{R}^{\top} (\tilde{R} x) + x
        """
        y = torch.sparse.mm(self.norm_inter, x)
        y = torch.sparse.mm(self.norm_inter_t, y) * (-2)
        y += x
        return y

    def _cheby_recurrence(self, x, init, apply_operator=False):
        r"""Chebyshev recurrence, :math:`T_k = 2 x T_{k-1} - T_{k-2}`.

        ``x`` is either a tensor of Chebyshev nodes (elementwise product) or,
        when ``apply_operator`` is set, the shifted Laplacian operator applied
        through :meth:`_apply_laplacian`.

        Returns:
            torch.Tensor: bases of shape ``(order + 1, N, B)``.
        """
        if self.order == 0:
            return torch.stack([init])
        if apply_operator:
            output = [init, self._apply_laplacian(init)]
            for _ in range(2, self.order + 1):
                output.append(self._apply_laplacian(output[-1]) * 2 - output[-2])
        else:
            output = [init, x * init]
            for _ in range(2, self.order + 1):
                output.append(x * output[-1] * 2 - output[-2])
        return torch.stack(output)

    def _plateau(self):
        r"""Compute the plateau-shaped target filter response at the Chebyshev
        nodes of the target transfer function, rounded to 3 decimals.
        """
        j = torch.arange(self.order + 1, dtype=torch.float32)
        # For order 0 the transfer function is evaluated at cos(0) = 1.
        if self.order == 0:
            c = torch.ones(1)
        else:
            c = torch.cos((self.order - j) / self.order * math.pi).round(decimals=3)
        output = torch.zeros_like(c)
        output[c < 0] = (-c[c < 0]).pow(self.flatness) * 0.5 + 0.5
        output[c >= 0] = (c[c >= 0]).pow(self.flatness) * (-0.5) + 0.5
        return output.round(decimals=3)

    def _fit_cheby_filter(self, inter):
        r"""Precompute the normalized interaction matrix and the Chebyshev
        interpolation coefficients of the plateau target function.
        """
        norm_inter = self._get_norm_inter(inter)
        self.norm_inter = self._sparse_coo_tensor(norm_inter)  # (num_users, num_items)
        self.norm_inter_t = self._sparse_coo_tensor(
            norm_inter.T.tocoo()
        )  # (num_items, num_users)

        # Chebyshev nodes and target transfer function values
        nodes = torch.arange(1, (self.order + 1) + 1, dtype=torch.float32)
        nodes = torch.cos(((self.order + 1) + 0.5 - nodes) / (self.order + 1) * math.pi)
        target = self._plateau()
        # Chebyshev interpolation coefficients
        bases = self._cheby_recurrence(x=nodes, init=target)
        coeffs = bases.sum(dim=1) * (2 / (self.order + 1))
        coeffs[0] /= 2
        self.coeffs = coeffs.to(self.device)

    def _fit_ideal_filter(self, inter):
        r"""Precompute the ideal-pass filter basis (top-``eta`` right singular
        vectors of :math:`\tilde{R}`) when ``eta > 0`` and ``alpha > 0``.
        """
        if not (self.threshold > 0 and self.weight > 0):
            self.ideal_pass = None
            return
        norm_inter = self._get_norm_inter(inter)
        # The truncated SVD requires a rank strictly smaller than the matrix,
        # so cap the number of singular vectors on small datasets.
        k = min(self.threshold, min(norm_inter.shape) - 1)
        _, _, vt = svds(norm_inter, which="LM", k=k, random_state=self.svd_random_state)
        self.ideal_pass = torch.from_numpy(vt.T.copy()).to(
            self.device
        )  # (num_items, k)

    def _fit_degree_norm(self, inter):
        r"""Precompute the item-degree pre/post normalization vectors when
        ``beta > 0``. Zero-degree items are zeroed out.
        """
        if not (self.power > 0):
            self.pre_normalize = None
            self.post_normalize = None
            return
        item_degree = torch.from_numpy(np.array(inter.sum(axis=0)).flatten()).float()
        zero_mask = item_degree == 0
        pre_norm = item_degree.clamp(min=1).pow(-self.power)
        post_norm = item_degree.clamp(min=1).pow(self.power)
        pre_norm[zero_mask] = 0
        post_norm[zero_mask] = 0
        self.pre_normalize = pre_norm.to(self.device)
        self.post_normalize = post_norm.to(self.device)

    def forward(self, signal):
        r"""Filter the raw interaction signal ``(batch_size, num_items)`` through
        the Chebyshev and ideal-pass filters:

        ``output = cheby(norm_pre(signal)) + ideal(norm_pre(signal))`` and
        ``return norm_post(output)``.
        """
        if self.power > 0:
            signal = signal * self.pre_normalize
        output = self._cheby_forward(signal)
        if self.threshold > 0 and self.weight > 0:
            output = output + self._ideal_forward(signal)
        if self.power > 0:
            output = output * self.post_normalize
        return output

    def _cheby_forward(self, signal):
        r"""Apply the Chebyshev filter to ``signal`` of shape ``(batch_size, num_items)``."""
        bases = self._cheby_recurrence(
            x=None, init=signal.T, apply_operator=True
        )  # (order + 1, num_items, batch_size)
        return torch.einsum("K,KNB->BN", self.coeffs, bases)

    def _ideal_forward(self, signal):
        r"""Apply the ideal-pass filter to ``signal`` of shape ``(batch_size, num_items)``."""
        ideal_preds = signal @ self.ideal_pass @ self.ideal_pass.T
        return ideal_preds * self.weight

    def calculate_loss(self, interaction):
        return torch.nn.Parameter(torch.zeros(1))

    def _filter_interaction_matrix(self, user):
        r"""Gather the raw interaction rows of ``user`` (numpy array) as a dense
        signal on the model device.
        """
        signal = self.interaction_matrix[user, :].toarray()
        return torch.from_numpy(signal).float().to(self.device)

    def predict(self, interaction):
        user = interaction[self.USER_ID].cpu().numpy()
        item = interaction[self.ITEM_ID].cpu().numpy()

        scores = self.forward(self._filter_interaction_matrix(user))
        return scores[
            torch.arange(len(item)), torch.from_numpy(item).long().to(self.device)
        ]

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID].cpu().numpy()

        signal = self._filter_interaction_matrix(user)
        return self.forward(signal)
