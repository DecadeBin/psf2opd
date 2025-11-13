#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright 2024 Ziyang Yu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Complex- and real-valued Zernike polynomials.
Adapted from Zernike by Jacopo Antonello et al.
Originally https://github.com/jacopoantonello/zernike
"""

from abc import ABC, abstractmethod
from math import factorial

import numpy as np
import torch
from torch.linalg import lstsq
torch.set_default_dtype(torch.float64)

class Zern(ABC):
    """Shared code for `RZern` and `CZern`.

    This is an abstract class, use `RZern` and `CZern` instead. Only
    `NORM_NOLL` is implemented. The polynomials are ordered and normalised
    according to [N1976]_ and [M1994]_, see also Appendix A in [A2015]_.

    References
    ----------
    ..  [N1976] R. Noll, "Zernike polynomials and atmospheric turbulence,"
        J. Opt. Soc. Am.  66, 207-211 (1976). `doi
        <http://dx.doi.org/10.1364/JOSA.66.000207>`__.
    ..  [M1994] V. N. Mahajan, "Zernike circle polynomials and optical
        aberrations of systems with circular pupils," Appl. Opt. 33, 8121-8124
        (1994). `doi <http://dx.doi.org/10.1364/AO.33.008121>`__.
    ..  [A2015] Jacopo Antonello and Michel Verhaegen, "Modal-based phase
        retrieval for adaptive optics," J. Opt. Soc. Am. A 32, 1160-1170
        (2015). `url <http://dx.doi.org/10.1364/JOSAA.32.001160>`__.

    """

    # unimplemented, ENZ papers of Janssen, Braat, etc.
    NORM_ZERNIKE = 0
    # Noll/Mahajan's normalisation, unit variance over the unit disk
    NORM_NOLL = 1

    def _print_rhotab(self):
        for i in range(self.nk):
            for j in range(self.n + 1):
                print('{:< 3.3f} '.format(self.rhotab[i, j]), end='')
            print('')

    def _print_nmtab(self):
        for i in range(self.nk):
            print('{:< d} {:< d}'.format(self.ntab[i], self.mtab[i]))

    def _make_rhotab_row(self, c, n, m):
        # col major, row i, col j
        self.coefnorm[c] = self.ck(n, m)
        for s in range((n - m) // 2 + 1):
            self.rhotab[c, self.n - (n - 2 * s)] = (
                ((-1)**s) * factorial(n - s) /
                (factorial(s) * factorial((n + m) // 2 - s) *
                 factorial((n - m) // 2 - s)))

    def __init__(self, n, normalise=NORM_NOLL, device=None):
        """Initialise Zernike polynomials up to radial order `n`.

        This is an abstract class, use `RZern` and `CZern` instead. Only
        `NORM_NOLL` is implemented.

        Args:
            n (int): radial order.
            normalise (int): normalisation scheme.
            device (str): device to use, e.g., 'cpu' or 'cuda'.

        """

        self.shape = None
        self.torch_dtype = torch.float64
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device('cpu')

        nk = (n + 1) * (n + 2) // 2
        self.n = n
        self.nk = nk
        self.normalise = normalise
        assert (self.normalise == self.NORM_NOLL)

        # coefficients of R_n^m(\rho), see [N1976]_
        rhotab = torch.zeros((nk, n + 1), dtype=torch.float32, device=self.device)
        # coefficients of \int R_n^m(\rho) \rho \,d\rho
        rhoitab = torch.zeros((nk, n + 3), dtype=torch.float32, device=self.device)
        ntab = torch.zeros(nk, dtype=torch.int32, device=self.device)
        mtab = torch.zeros(nk, dtype=torch.int32, device=self.device)
        coefnorm = torch.zeros(nk, dtype=torch.float32, device=self.device)

        self.rhotab = rhotab
        self.rhoitab = rhoitab
        self.ntab = ntab
        self.mtab = mtab
        self.coefnorm = coefnorm

        self.rhotab[0, n] = 1.0
        self.coefnorm[0] = 1.0

        for ni in range(1, n + 1):
            for mi in range(-ni, ni + 1, 2):
                k = self.nm2noll(ni, mi) - 1
                self._make_rhotab_row(k, ni, abs(mi))
                ntab[k], mtab[k] = ni, mi

        # make rhoitab
        for ci in range(nk):
            for ni in range(n + 1):
                self.rhoitab[ci, ni] = self.rhotab[ci, ni] / (n + 2 - ni)

    @staticmethod
    def nm2noll(n, m):
        """Convert indices `(n, m)` to the Noll's index `k`.

        Note that Noll's index `k` starts from one and Python indexing is
        zero-based.

        """
        k = n * (n + 1) // 2 + abs(m)
        if (m <= 0 and n % 4 in (0, 1)) or (m >= 0 and n % 4 in (2, 3)):
            k += 1
        return k


    def Rnm(self, k, rho):
        r"""Compute the `k`-th radial polynomial :math:`R_n^m(\rho)`.

        The radial polynomial is defined in Eq. (2) of [N1976]_ and Eq. (2) of
        [M1994]_.

        References
        ----------
        ..  [N1976] R. Noll, "Zernike polynomials and atmospheric turbulence,"
            J. Opt. Soc. Am.  66, 207-211 (1976). `doi
            <http://dx.doi.org/10.1364/JOSA.66.000207>`__.
        ..  [M1994] V. N. Mahajan, "Zernike circle polynomials and optical
            aberrations of systems with circular pupils," Appl. Opt.  33,
            8121–8124 (1994). `doi
            <http://dx.doi.org/10.1364/AO.33.008121>`__.

        """
        return self.polyval(self.rhotab[k, :], rho)


    def polyval(self, p, x):
        """Adapted for `numpy.polyval`.
        poly1d function is unimplemented
        """
        y = torch.zeros_like(x, device=self.device)
        for i in range(len(p)):
            y = y * x + p[i]
        return y


    def I_Rnmrho(self, k, rho):
        r"""Compute :math:`\int R_n^m(\rho)\rho`."""
        return sum([(rho**(self.n + 2 - i)) * self.rhoitab[k, i]
                    for i in range(self.n + 3)])

    @abstractmethod
    def angular(self, k, theta):
        pass

    def radial(self, k, rho):
        return self.coefnorm[k] * self.Rnm(k, rho)

    def vect(self, Phi):
        r"Reshape `Phi` into a vector"
        return Phi.flatten()

    def matrix(self, Phi):
        r"Reshape `Phi` into a matrix"
        if self.shape is None:
            raise ValueError('Use make_cart_grid() to define the shape first')
        elif self.shape[0] * self.shape[1] != Phi.numel():
            raise ValueError('Phi.shape should be {}'.format(self.shape))
        return Phi.view(self.shape)

    def make_cart_grid(self, xx, yy, unit_circle=True):
        r"""Make a cartesian grid to evaluate the Zernike polynomials.

        Parameters
        ----------
        - `xx`: `torch` tensor generated with `torch.meshgrid()`.
        - `yy`: `torch` tensor generated with `torch.meshgrid()`.
        - `unit_circle`: set `np.nan` for points where :math:`\rho > 1`.

        Examples
        --------

        .. code:: python

            import torch
            from zernike import RZern

            cart = RZern(6)
            dd = torch.linspace(-1.0, 1.0, 200)
            xv, yv = torch.meshgrid(dd, dd)
            cart.make_cart_grid(xv, yv)

        Notes
        -----
        `ZZ` is stored with `order='F'`.

        """
        self.ZZ = torch.zeros((xx.numel(), self.nk),
                           dtype=torch.float64,
                           device=self.device)
        self.shape = xx.shape
        rho = torch.sqrt(xx**2 + yy**2)
        theta = torch.atan2(yy, xx)
        if self.valid_mask==None:
            self.valid_mask = (rho <= 1.0) & (rho>=self.epsilon)

        for k in range(self.nk):
            prod = self.radial(k, rho) * self.angular(k, theta)
            # if unit_circle:
            #     prod[rho > 1.0] = float('nan')
            prod = torch.where(self.valid_mask, prod, torch.tensor(0., device=self.device))
            self.ZZ[:, k] = self.vect(prod)

    def eval_grid(self, a_batch, matrix=True):
        """批量评估Zernike多项式相位面"""
        if a_batch.shape[1] != self.nk:
            raise ValueError(f'a_batch shape {a_batch.shape} invalid, expected [B, {self.nk}]')

        # 矩阵乘法 [B, nk] @ [nk, h*w] → [B, h*w]
        Phi = torch.matmul(a_batch, self.ZZ.T)

        if matrix:
            return Phi.view(-1, *self.shape)  # [B, h, w]
        return Phi

    def fit_cart_grid(self, Phi_batch, rcond=None):
        """批量拟合Zernike系数"""
        # 输入验证：Phi_batch形状应为[B, h, w]
        B, h_in, w_in = Phi_batch.shape
        if (h_in, w_in) != self.shape:
            raise ValueError(f"Input shape {Phi_batch.shape} doesn't match grid {self.shape}")

        # 展平相位图 [B, h*w]
        vPhi_batch = Phi_batch.contiguous().view(B, -1)

        # 生成有效数据掩码（假设所有样本的NaN分布一致）
        sample_mask = torch.isfinite(vPhi_batch[0])  # 取第一个样本的掩码
        valid_mask = torch.isfinite(self.ZZ[:, 0]) & sample_mask
        zfA = self.ZZ[valid_mask, :]  # [valid_pixels, nk]

        # 提取有效相位数据 [B, valid_pixels]
        Phi_valid = vPhi_batch[:, valid_mask]

        # 批量求解最小二乘问题（矩阵分解复用提升性能）
        LHS = zfA.T @ zfA  # [nk, nk]
        RHS = zfA.T @ Phi_valid.T  # [nk, B]
        a_batch = torch.linalg.solve(LHS, RHS).T  # [B, nk]

        return a_batch



    # def eval_grid(self, a, matrix=False):
    #     """Evaluate the Zernike polynomials using the coefficients in `a`.
    #
    #     Parameters
    #     ----------
    #     - `a`: Zernike coefficients.
    #
    #     Returns
    #     -------
    #     -   `Phi`: a `torch` vector in column major order. Use the `vect()` or
    #         `matrix()` methods to flatten or unflatten the matrix.
    #     -   `matrix`: return a matrix instead of a vector
    #
    #     Examples
    #     --------
    #
    #     .. code:: python
    #
    #         import torch
    #         import matplotlib.pyplot as plt
    #         from zernike import RZern
    #
    #         cart = RZern(6)
    #         L, K = 200, 250
    #         ddx = torch.linspace(-1.0, 1.0, K)
    #         ddy = torch.linspace(-1.0, 1.0, L)
    #         xv, yv = torch.meshgrid(ddx, ddy)
    #         cart.make_cart_grid(xv, yv)
    #
    #         c = torch.zeros(cart.nk)
    #         plt.figure(1)
    #         for i in range(1, 10):
    #             plt.subplot(3, 3, i)
    #             c *= 0.0
    #             c[i] = 1.0
    #             Phi = cart.eval_grid(c, matrix=True)
    #             plt.imshow(Phi, origin='lower', extent=(-1, 1, -1, 1))
    #             plt.axis('off')
    #
    #         plt.show()
    #
    #     """
    #     if a.numel() != self.nk:
    #         raise ValueError('a.size = {} but self.nk = {}'.format(
    #             a.numel(), self.nk))
    #     Phi = torch.matmul(self.ZZ, a)
    #     # Phi = self.ZZ.bmm( a)
    #
    #     if matrix:
    #         return self.matrix(Phi)
    #     else:
    #         return Phi
    #
    # def fit_cart_grid(self, Phi, rcond=None):
    #     """Fit a cartesian grid using least-squares.
    #
    #     Parameters
    #     ----------
    #     - `Phi`: cartesian grid, e.g., generated with make_cart_grid().
    #     - `rcond`: rcond supplied to `lstsq`
    #
    #     Returns
    #     -------
    #     -   `a`, `torch` vector of Zernike coefficients
    #     -   `res`, see `lstsq`
    #     -   `rnk`, see `lstsq`
    #     -   `sv`, see `lstsq`
    #
    #     Examples
    #     --------
    #
    #     .. code:: python
    #
    #         import torch
    #         import matplotlib.pyplot as plt
    #         from zernike import RZern
    #
    #         cart = RZern(6)
    #         L, K = 200, 250
    #         ddx = torch.linspace(-1.0, 1.0, K)
    #         ddy = torch.linspace(-1.0, 1.0, L)
    #         xv, yv = torch.meshgrid(ddx, ddy)
    #         cart.make_cart_grid(xv, yv)
    #
    #         c0 = torch.randn(cart.nk)
    #         Phi = cart.eval_grid(c0, matrix=True)
    #         c1 = cart.fit_cart_grid(Phi)[0]
    #         plt.figure(1)
    #         plt.subplot(1, 2, 1)
    #         plt.imshow(Phi, origin='lower', extent=(-1, 1, -1, 1))
    #         plt.axis('off')
    #         plt.subplot(1, 2, 2)
    #         plt.plot(range(1, cart.nk + 1), c0, marker='.')
    #         plt.plot(range(1, cart.nk + 1), c1, marker='.')
    #
    #         plt.show()
    #
    #     """
    #     vPhi = self.vect(Phi)
    #     zfm = torch.logical_and(torch.isfinite(self.ZZ[:, 0]), torch.isfinite(vPhi))
    #     zfA = self.ZZ[zfm, :]
    #     Phi1 = vPhi[zfm]
    #
    #     a, res, rnk, sv = lstsq(torch.matmul(zfA.T, zfA),
    #                             torch.matmul(zfA.T, Phi1),
    #                             rcond=rcond)
    #
    #     return a, res, rnk, sv

class CZern(Zern):
    r"""Complex-valued Zernike polynomials.

    .. math::

        \mathcal{N}_k(\rho, \theta) = \mathcal{N}_n^m(\rho, \theta)

        \mathcal{N}_n^m(\rho, \theta) = c_n^m R_n^{|m|}(\rho)\exp(i m\theta)

        c_n^m = \sqrt{n + 1}

        \int |mathcal{N}_k(rho, theta)|^2 \rho d\rho d\theta = \pi, \;
        \text{for} \; k > 1

    See Eq. (A5) in [A2015]_.

    References
    ----------
    ..  [N1976] R. Noll, "Zernike polynomials and atmospheric turbulence,"
        J. Opt. Soc. Am.  66, 207-211 (1976). `doi
        <http://dx.doi.org/10.1364/JOSA.66.000207>`__.
    ..  [M1994] V. N. Mahajan, "Zernike circle polynomials and optical
        aberrations of systems with circular pupils," Appl. Opt. 33, 8121–8124
        (1994). `doi <http://dx.doi.org/10.1364/AO.33.008121>`__.
    ..  [A2015] Jacopo Antonello and Michel Verhaegen, "Modal-based phase
        retrieval for adaptive optics," J. Opt. Soc. Am. A 32, 1160-1170
        (2015). `url <http://dx.doi.org/10.1364/JOSAA.32.001160>`__.

    """
    def __init__(self, n, normalise=Zern.NORM_NOLL, device=None):
        super(CZern, self).__init__(n, normalise, device)
        self.torch_dtype = torch.complex64

    def ck(self, n, m):
        return torch.sqrt(torch.tensor(n + 1.0, dtype=torch.float32, device=self.device))

    def angular(self, j, theta):
        m = self.mtab[j]
        return torch.exp(1j * m * theta)


class RZern(Zern):
    r"""Real-valued Zernike polynomials.

    .. math::

        \mathcal{Z}_k(\rho, \theta) = \mathcal{Z}_n^m(\rho, \theta)

        \mathcal{Z}_n^m(\rho, \theta) = c_n^m R_n^{|m|}(\rho)
        \Theta_n^m(\theta)

        c_n^m =
        \begin{cases}
            \sqrt{n + 1} & m = 0\\
            \sqrt{2(n + 1)} & m \neq 0
        \end{cases}

        \Theta_n^m(\theta) =
        \begin{cases}
            \cos(m\theta) & m \ge 0\\
            -\sin(m\theta) & m < 0
        \end{cases}

        \int |\mathcal{Z}_k(rho, theta)|^2 \rho d\rho d\theta = \pi, \;
        \text{for} \; k > 1

    See Eq. (A1) in [A2015]_.

    References
    ----------
    ..  [N1976] R. Noll, "Zernike polynomials and atmospheric turbulence,"
        J. Opt. Soc. Am.  66, 207-211 (1976). `doi
        <http://dx.doi.org/10.1364/JOSA.66.000207>`__.
    ..  [M1994] V. N. Mahajan, "Zernike circle polynomials and optical
        aberrations of systems with circular pupils," Appl. Opt. 33, 8121–8124
        (1994). `doi <http://dx.doi.org/10.1364/AO.33.008121>`__.
    ..  [A2015] Jacopo Antonello and Michel Verhaegen, "Modal-based phase
        retrieval for adaptive optics," J. Opt. Soc. Am. A 32, 1160-1170
        (2015). `url <http://dx.doi.org/10.1364/JOSAA.32.001160>`__.

    """
    def __init__(self, n, epsilon = 0,normalise=Zern.NORM_NOLL, device=None,valid_mask = None):
        super(RZern, self).__init__(n, normalise, device)
        self.torch_dtype = torch.float32
        self.epsilon = epsilon
        self.valid_mask = valid_mask

    def ck(self, n, m):
        if self.normalise == self.NORM_NOLL:
            if m == 0:
                return torch.sqrt(torch.tensor(n + 1.0, dtype=torch.float32, device=self.device))
            else:
                return torch.sqrt(torch.tensor(2.0 * (n + 1.0), dtype=torch.float32, device=self.device))
        else:
            return torch.tensor(1.0, dtype=torch.float32, device=self.device)

    def angular(self, j, theta):
        m = self.mtab[j]
        if m >= 0:
            return torch.cos(m * theta)
        else:
            return torch.sin(-m * theta)

class RZernAnnular(RZern):
    def __init__(self, n, epsilon, device=None,valid_mask = None):
        super().__init__(n, normalise=self.NORM_NOLL, device=device)
        self.eps = epsilon  # 遮挡比 ε
        # 预分配环形径向表
        self.R_ann = torch.zeros_like(self.rhotab)  # 同形状：[(n+1)(n+2)/2, n+1]
        self._make_annular_rhotab()
        self.valid_mask = valid_mask
    def _make_annular_rhotab(self):
        """按式 (94)–(96) 递归构造 R_m^n(ρ;ε)"""
        # 先把原来的圆形 rhotab 复制到 R_ann
        self.R_ann[:] = self.rhotab.clone()
        # 对每个 (n,m) 逐级正交化
        for ni in range(self.n + 1):
            for mi in range(0, ni + 1, 2):
                k = self.nm2noll(ni, mi) - 1
                # 跳过最低阶：当 n=m 时，R_nn(ρ;ε) = ρ^n / sqrt(sum ε^{2i})
                if ni == mi:
                    norm = (sum(self.eps**(2*i) for i in range(ni+1))) **0.5
                    # 在 rhotab 存储系数：ρ^{n-2s} 仅 s=0 项非零
                    self.R_ann[k, self.n - ni] = 1.0 / norm
                    continue
                # 否则按 Gram–Schmidt
                # 首先取出原圆形系数
                orig = self.rhotab[k]
                # 构造当前行
                new = orig.clone()
                for i in range(1, (ni-mi)//2 + 1):
                    k2 = self.nm2noll(ni-2*i, mi) - 1
                    # 计算内积 ⟨R_m^n, R_m^{n-2i}(·;ε)⟩_{ρ∈[ε,1]}
                    # = 2/(1-ε^2) ∫_ε^1 Rmn(ρ)·R_ann[k2](ρ)·ρ dρ
                    # 在离散点上近似或用解析公式预计算，这里示意用矩阵积分
                    # 真实应用中可预先构造稠密ρ向量后向量化计算
                    # 下面伪代码表示该步骤：
                    # inner = integrate( orig(ρ)*eval_ann(k2,ρ)*ρ , ρ=ε..1 ) * 2/(1-ε**2)
                    inner = self._compute_annular_inner(k, k2)
                    # 减去投影
                    new -= inner * self.R_ann[k2]
                # 归一化因子 ω_mn 按式 (96)
                # norm2 = (1-ε^2)/(2(n+1)) ∫_ε^1 new(ρ)^2 ρ dρ
                norm2 = self._compute_annular_norm2(ni, mi, new)
                self.R_ann[k] = new / torch.sqrt(norm2)

    def radial(self, k, rho):
        """重载：返回环形径向多项式 R_m^n(ρ;ε)"""
        # polyval 对应 rhotab，但这里用 R_ann
        coeff = self.R_ann[k]
        # 按原 poly 值计算
        y = torch.zeros_like(rho)
        for i in range(len(coeff)):
            y = y * rho + coeff[i]
        return coeff.new_tensor(self.coefnorm[k]) * y

    def _compute_annular_inner(self, k1, k2):
        """计算 ⟨R^{n1}_{m}(ρ), R^{n2}_{m}(ρ;ε)⟩_{ρ∈[ε,1]} = 2/(1-ε²) ∫_ε¹ R1(ρ)·R2(ρ)·ρ dρ"""
        # 构造径向采样
        N_rho = 2000
        rho = torch.linspace(self.eps, 1.0, N_rho, device=self.device, dtype=torch.float64)
        # 计算两个多项式在这些点上的值
        # 原圆形多项式用 self.rhotab[k1]
        coeff1 = self.rhotab[k1].to(dtype=torch.float64, device=self.device)
        y1 = torch.zeros_like(rho)
        for c in coeff1:
            y1 = y1 * rho + c
        # 环形多项式用 self.R_ann[k2]
        coeff2 = self.R_ann[k2].to(dtype=torch.float64, device=self.device)
        y2 = torch.zeros_like(rho)
        for c in coeff2:
            y2 = y2 * rho + c
        # 数值积分：∫ y1*y2 * ρ dρ
        integrand = y1 * y2 * rho
        integral = torch.trapz(integrand, rho)
        # 乘上归一化因子 2/(1-ε²)
        return 2.0 * integral / (1.0 - self.eps**2)

    def _compute_annular_norm2(self, n, m, new_coeff):
        """计算 ∥new(ρ)∥² = (1-ε²)/(2(n+1))⁻¹ ∫_ε¹ new(ρ)² ρ dρ"""
        # new_coeff 是一个长度 n+1 的系数向量，对应 ρ^{n-2s} 项
        N_rho = 2000
        rho = torch.linspace(self.eps, 1.0, N_rho, device=self.device, dtype=torch.float64)
        # 计算 new(ρ)
        y = torch.zeros_like(rho)
        for c in new_coeff.to(dtype=torch.float64, device=self.device):
            y = y * rho + c
        integrand = y**2 * rho
        integral = torch.trapz(integrand, rho)
        # 由式 (96) 可知 norm2 = (1-ε²)/(2(n+1)) * integral
        return (1.0 - self.eps**2) * integral / (2.0 * (n + 1))

    def make_cart_grid(self, xx, yy, unit_circle=True):
        r"""Make a cartesian grid to evaluate the Zernike polynomials.

        Parameters
        ----------
        - `xx`: `torch` tensor generated with `torch.meshgrid()`.
        - `yy`: `torch` tensor generated with `torch.meshgrid()`.
        - `unit_circle`: set `np.nan` for points where :math:`\rho > 1`.

        Examples
        --------

        .. code:: python

            import torch
            from zernike import RZern

            cart = RZern(6)
            dd = torch.linspace(-1.0, 1.0, 200)
            xv, yv = torch.meshgrid(dd, dd)
            cart.make_cart_grid(xv, yv)

        Notes
        -----
        `ZZ` is stored with `order='F'`.

        """
        self.ZZ = torch.zeros((xx.numel(), self.nk),
                           dtype=torch.float64,
                           device=self.device)
        self.shape = xx.shape
        rho = torch.sqrt(xx**2 + yy**2)
        theta = torch.atan2(yy, xx)
        if self.valid_mask==None:
            self.valid_mask = (rho <= 1.0) & (rho>=self.eps)

        for k in range(self.nk):
            prod = self.radial(k, rho) * self.angular(k, theta)
            # if unit_circle:
            #     prod[rho > 1.0] = float('nan')
            prod = torch.where(self.valid_mask, prod, torch.tensor(0., device=self.device))
            self.ZZ[:, k] = self.vect(prod)
if __name__ == "__main__":
    sample_delta = 35
    radial_order = 7
    x = torch.linspace(-1, 1, sample_delta).cuda()
    y = torch.linspace(-1, 1, sample_delta).cuda()
    xv, yv = torch.meshgrid(x, y)
    # 初始化Zernike多项式
    cart = RZern(radial_order,device='cuda:0')
    cart.make_cart_grid(xv, yv)

    opd = torch.rand(1,1,sample_delta,sample_delta).cuda()
    f,c,_,_ = opd.shape

    coff = cart.fit_cart_grid(opd.reshape(-1,sample_delta,sample_delta))

    coff = coff.contiguous().view(f,c,-1)
    opd_recon = cart.eval_grid(coff, matrix=True)
    print(1)


