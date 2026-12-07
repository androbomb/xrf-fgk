import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import warnings
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from xrf_fgk import analyze_cube, fit_tsne, fit_laplacian, fit_gk, fit_pca, memberships_from_squared_distances, save_analysis, gpu_memory_report


def data():
    rng = np.random.default_rng(42)
    return np.r_[rng.normal([-3, 0], [.4, .9], (40, 2)),
                 rng.normal([3, 0], [.4, .9], (40, 2))]


def fit(X=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fit_gk(data() if X is None else X, 2, **kw)


class PCATests(unittest.TestCase):
    def test_feature_centering_scaling(self):
        X = np.array([[1, 100, 4], [2, 300, 4], [6, 200, 4], [4, 500, 4.]])
        p = fit_pca(X, 3)
        assert_allclose(p.mean, X.mean(0))
        assert_allclose(p.scale, [X[:, 0].std(), X[:, 1].std(), 1])
        assert_allclose(p.scores.mean(0), 0, atol=1e-14)
        assert_allclose(p.inverse_transform(p.scores), X, atol=1e-12)
        assert_allclose(p.transform(X), p.scores)

    def test_covariance_eigenvalues(self):
        X = data()
        p = fit_pca(X, 2, standardize=False)
        assert_allclose(p.explained_variance, np.linalg.eigvalsh(np.cov(X.T))[::-1])
        assert_allclose(p.explained_variance_ratio.sum(), 1)

    def test_invalid_pca(self):
        for X, n in [(np.ones((4, 2)), 1), (np.ones((1, 2)), 1), (data(), 3), (data(), 0)]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                fit_pca(X, n)
        with self.assertRaises(ValueError):
            fit_pca([[1, 2], [np.nan, 3]], 1)


class GKTests(unittest.TestCase):
    def test_membership_formula_and_zero_ties(self):
        assert_allclose(memberships_from_squared_distances([[1, 4]], 2), [[.8, .2]])
        assert_allclose(memberships_from_squared_distances([[0, 0, 4], [0, 2, 3]], 2),
                        [[.5, .5, 0], [1, 0, 0]])

    def test_close_to_hard_limit(self):
        u = memberships_from_squared_distances([[1e-200, 1e200], [2, 2]], 1.00001)
        assert_allclose(u, [[1, 0], [.5, .5]])

    def test_objective_and_predict_are_consistent(self):
        X = data()
        r = fit(X, seed=3)
        d2 = np.column_stack([np.einsum('ni,ij,nj->n', X-c, a, X-c)
                              for c, a in zip(r.centers, r.metrics)])
        assert_allclose(r.objective_history[-1], np.sum(r.memberships**r.m * d2))
        assert_allclose(r.predict_memberships(X), r.memberships, atol=1e-12)
        assert_allclose(r.memberships.sum(1), 1)
        self.assertTrue(np.all(r.memberships >= 0))
        assert_allclose(np.linalg.det(r.metrics), 1, atol=1e-9)

    def test_independent_one_step_reference(self):
        X = data()
        U = np.full((80, 2), .2); U[:40, 0] = .8; U[40:, 1] = .8
        m, ridge = 2.3, 1e-4
        r = fit(X, initial_memberships=U, m=m, reg_covar=ridge, max_iter=1)
        w = U**m
        C = w.T @ X / w.sum(0)[:, None]
        d2 = []
        for i in range(2):
            D = X-C[i]
            F = sum(w[j, i]*np.outer(D[j], D[j]) for j in range(len(X))) / w[:, i].sum()
            F += ridge * np.eye(2)
            A = np.linalg.det(F)**.5 * np.linalg.inv(F)
            d2.append(np.sum((D @ A)*D, axis=1))
        ds = np.column_stack(d2)
        expected = 1 / np.sum((ds[:, :, None]/ds[:, None, :])**(1/(m-1)), axis=2)
        assert_allclose(r.centers, C)
        assert_allclose(r.memberships, expected, rtol=1e-11)

    def test_rank_deficient_and_duplicate_samples(self):
        x = np.arange(10.)
        r = fit(np.column_stack([x, x, x*0]))
        self.assertTrue(np.isfinite(r.memberships).all())
        r = fit(np.ones((8, 2)))
        assert_allclose(r.memberships, .5)

    def test_seed_and_input_immutability(self):
        X = data(); before = X.copy()
        a, b = fit(X, seed=7), fit(X, seed=7)
        assert_array_equal(X, before)
        assert_array_equal(a.memberships, b.memberships)

    def test_convergence_and_iteration_limit(self):
        r = fit(max_iter=1000)
        self.assertTrue(r.converged)
        self.assertLessEqual(r.membership_delta, 1e-6)
        with self.assertWarns(RuntimeWarning):
            r = fit_gk(data(), 2, max_iter=1)
        self.assertFalse(r.converged)
        self.assertEqual(r.n_iter, 1)

    def test_invalid_parameters_and_empty_cluster(self):
        for args in [dict(m=1), dict(m=np.nan), dict(max_iter=0), dict(reg_covar=0),
                     dict(tol=-1), dict(seed=-1), dict(backend='cuda')]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                fit(**args)
        with self.assertRaises(ValueError):
            fit(initial_memberships=np.tile([1., 0.], (80, 1)))
        with self.assertRaises(ValueError):
            fit_gk(data(), 81)
        with self.assertRaises(ValueError):
            fit_gk([[1., np.inf], [2., 3]], 2)

    def test_cluster_permutation(self):
        rng = np.random.default_rng(1)
        u = rng.uniform(.1, 1, (80, 2)); u /= u.sum(1, keepdims=True)
        a = fit(initial_memberships=u)
        b = fit(initial_memberships=u[:, ::-1])
        assert_allclose(a.memberships, b.memberships[:, ::-1], atol=1e-8)


class BatchedGKTests(unittest.TestCase):
    def test_batched_matches_full_batch(self):
        X = data()
        a = fit(X, max_iter=25, tol=1e-6, seed=5)
        b = fit(X, max_iter=25, tol=1e-6, seed=5, batch_size=17)
        assert_allclose(a.memberships, b.memberships, atol=1e-6)
        assert_allclose(a.centers, b.centers, atol=1e-6)
        assert_allclose(a.metrics, b.metrics, atol=1e-6)
        self.assertEqual(a.converged, b.converged)
        np.testing.assert_allclose(a.objective_history, b.objective_history, atol=1e-4)

    def test_batched_rejects_invalid(self):
        with self.assertRaises(ValueError):
            fit_gk(data(), 2, batch_size=0, seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            fit_gk(data(), 2, batch_size=10, seed=1, max_iter=2)  # must not raise

    def test_batch_size_recorded_on_result(self):
        X = data()
        r = fit_gk(X, 3, batch_size=50, seed=1, max_iter=3)
        self.assertEqual(r.batch_size, 50)
        full = fit_gk(X, 3, seed=1, max_iter=3)
        self.assertIsNone(full.batch_size)

    def test_cube_passes_batch_size_through(self):
        cube = np.random.default_rng(3).poisson(20, (4, 5, 6)).astype(float)
        mask = np.ones((4, 5), bool); mask[0, 1] = False
        cube[0, 1] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            r = analyze_cube(cube, n_components=2, n_clusters=2, mask=mask, batch_size=7)
        self.assertEqual(r.membership_maps.shape[:2], (4, 5))
        self.assertTrue(np.isfinite(r.clustering.centers).all())


class GPUReportTests(unittest.TestCase):
    def test_package_default_is_30_percent(self):
        import os
        r = gpu_memory_report()
        self.assertEqual(r['fraction'], 0.3)
        self.assertTrue(r['fraction_env_set'])
        self.assertIn('devices', r)
        self.assertIn('limit_bytes', r)

    def test_env_unset_reports_upstream_default(self):
        import os
        old = os.environ.pop('XLA_PYTHON_CLIENT_MEM_FRACTION', None)
        try:
            r = gpu_memory_report()
        finally:
            if old is not None:
                os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = old
        self.assertEqual(r['fraction'], 0.75)
        self.assertFalse(r['fraction_env_set'])

    def test_env_fraction_is_reported(self):
        import os
        old = os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION')
        os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.25'
        try:
            r = gpu_memory_report()
        finally:
            if old is None:
                del os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION']
            else:
                os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = old
        self.assertEqual(r['fraction'], 0.25)
        self.assertTrue(r['fraction_env_set'])


class CubeTests(unittest.TestCase):
    def setUp(self):
        self.cube = np.random.default_rng(3).poisson(20, (4, 5, 6)).astype(float)
        self.mask = np.ones((4, 5), bool); self.mask[0, 1] = False
        self.cube[0, 1] = np.nan

    def run_analysis(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return analyze_cube(self.cube, n_components=2, n_clusters=2,
                                mask=self.mask, energy=np.arange(6.))

    def test_mask_order_and_raw_preservation(self):
        old = self.cube.copy(); result = self.run_analysis()
        assert_array_equal(old, self.cube)
        self.assertTrue(np.isnan(result.membership_maps[0, 1]).all())
        self.assertEqual(result.labels[0, 1], -1)
        assert_allclose(result.membership_maps[self.mask], result.clustering.memberships)
        assert_allclose(result.pca.mean, self.cube[self.mask].mean(0))

    def test_invalid_cube(self):
        for args in [dict(), dict(mask=np.zeros((4, 5), bool)),
                     dict(mask=self.mask, energy=np.ones(6))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                analyze_cube(self.cube, n_components=2, n_clusters=2, **args)
        self.cube[1, 1] = 0
        with self.assertRaises(ValueError):
            self.run_analysis()

    def test_npz_roundtrip_and_overwrite_guard(self):
        result = self.run_analysis()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'result.npz'
            save_analysis(result, path, metadata={'energy_unit': 'keV'})
            with np.load(path, allow_pickle=False) as z:
                assert_allclose(z['membership_maps'], result.membership_maps, equal_nan=True)
                self.assertEqual(json.loads(str(z['metadata_json']))['schema_version'], 1)
                assert_allclose(z['energy'], result.energy)
            with self.assertRaises(FileExistsError):
                save_analysis(result, path)
            with self.assertRaises(ValueError):
                save_analysis(result, Path(tmp)/'other.npz', metadata={'bad': np.nan})
            self.assertFalse((Path(tmp)/'other.npz').exists())

    def test_metadata_roundtrip_records_pca_flags_and_batch_size(self):
        result = self.run_analysis()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.npz'
            save_analysis(result, path)
            with np.load(path, allow_pickle=False) as z:
                info = json.loads(str(z['metadata_json']))
            self.assertEqual(info['normalize_channel'], True)
            self.assertEqual(info['normalize_intensity'], False)
            self.assertIn('batch_size', info)
            self.assertEqual(info['standardize'], True)

    @unittest.skipUnless(importlib.util.find_spec('h5py'), 'h5py is not installed')
    def test_hdf5_roundtrip(self):
        import h5py
        result = self.run_analysis()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'result.h5'; save_analysis(result, path)
            with h5py.File(path) as f:
                assert_allclose(f['membership_maps'][:], result.membership_maps, equal_nan=True)
                self.assertEqual(json.loads(f.attrs['metadata_json'])['schema_version'], 1)
            with self.assertRaises((FileExistsError, OSError)):
                save_analysis(result, path)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'JAX is not installed')
class JAXTests(unittest.TestCase):
    def test_numpy_parity(self):
        import jax
        if not jax.config.x64_enabled:
            self.skipTest('Run with JAX_ENABLE_X64=1')
        a, b = fit(max_iter=5), fit(max_iter=5, backend='jax')
        assert_allclose(a.memberships, b.memberships, rtol=1e-7, atol=1e-9)
        p, q = fit_pca(data(), 2), fit_pca(data(), 2, backend='jax')
        assert_allclose(p.scores, q.scores, atol=1e-9)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'JAX is not installed')
class JAXEmbeddingsTests(unittest.TestCase):
    def test_jax_embeddings_run_and_are_deterministic(self):
        import jax
        if not jax.config.x64_enabled:
            self.skipTest('Run with JAX_ENABLE_X64=1')
        rng = np.random.default_rng(11)
        X = np.vstack([rng.normal([0, 0], 0.1, (30, 2)), rng.normal([5, 5], 0.1, (30, 2))])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a = fit_tsne(X, 2, perplexity=15.0, max_iter=50, seed=0, backend='jax')
            b = fit_tsne(X, 2, perplexity=15.0, max_iter=50, seed=0, backend='jax')
            c = fit_tsne(X, 2, perplexity=15.0, max_iter=50, seed=0, backend='numpy')
            assert_allclose(a.coordinates, c.coordinates, atol=1e-6)
            la = fit_laplacian(X, 2, backend='jax')
            lb = fit_laplacian(X, 2, backend='jax')
        assert_allclose(a.coordinates, b.coordinates, atol=1e-12)
        assert_allclose(la.coordinates, lb.coordinates, atol=1e-12)
        for r in (a, la):
            self.assertTrue(np.all(np.isfinite(r.coordinates)))
        self.assertEqual(la.eigenvalues.shape, (2,))


if __name__ == '__main__':
    unittest.main()


def _reference_fit(X, k, m, max_iter, reg, initial_U):
    """Small independent loop, written from the spec; not shared with the package."""
    U = initial_U.copy()
    history = []
    centers = None
    for _ in range(max_iter):
        w = U ** m
        mass = w.sum(0)
        centers = w.T @ X / mass[:, None]
        metrics = []
        for j in range(k):
            D = X - centers[j]
            F = sum(w[i, j] * np.outer(D[i], D[i]) for i in range(len(X))) / mass[j]
            F = F + reg * np.eye(X.shape[1])
            eig, vec = np.linalg.eigh(F)
            factors = np.exp(np.mean(np.log(eig)) - np.log(eig))
            metrics.append((vec * factors) @ vec.T)
        d2 = np.column_stack([np.sum((D := X - centers[j]) * (D @ metrics[j]), axis=1) for j in range(k)])
        d2 = np.maximum(d2, 0)
        logs = np.log(np.maximum(d2, np.finfo(float).tiny))
        logits = -(logs - logs.min(axis=1, keepdims=True)) / (m - 1)
        weights = np.exp(logits)
        normal = weights / weights.sum(axis=1, keepdims=True)
        zero_count = (d2 == 0).sum(axis=1)
        mask = zero_count > 0
        U = normal.copy()
        U[mask] = np.where((d2[mask] == 0), 1.0 / np.maximum(zero_count[mask, None], 1), 0)
        history.append(float(np.sum(U ** m * d2)))
    return U, centers, np.asarray(history)


class IndependentReferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.aniso = np.r_[rng.normal([0., 0., 0.], [0.1, 0.3, 0.06], (30, 3)),
                           rng.normal([6., 0., 6.], [3.0, 0.5, 2.2], (30, 3))]
        rng = np.random.default_rng(11)
        self.initial = rng.uniform(.1, 1., (60, 2))
        self.initial /= self.initial.sum(1, keepdims=True)

    def test_multi_iteration_reference_anisotropic(self):
        for m in (2.0, 1.5):
            with self.subTest(m=m):
                U, C, hist = _reference_fit(self.aniso, 2, m, 5, 1e-4, self.initial)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    r = fit_gk(self.aniso, 2, m=m, max_iter=5, reg_covar=1e-4,
                               seed=11, initial_memberships=self.initial)
                assert_allclose(r.memberships, U, atol=1e-10)
                assert_allclose(r.centers, C, atol=1e-10)
                assert_allclose(r.objective_history[-1], hist[-1], rtol=1e-10, atol=1e-10)

    def test_m_near_one_reference_zero_tie_fixture(self):
        X = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        U0 = np.full((4, 2), .5)
        U, C, hist = _reference_fit(X, 2, 1.00001, 3, 1e-6, U0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            r = fit_gk(X, 2, m=1.00001, max_iter=3, reg_covar=1e-6, seed=0, initial_memberships=U0)
        assert_allclose(r.centers, C, atol=1e-10)
        assert_allclose(r.memberships, U, atol=1e-8)

    def test_rank_deficient_reference(self):
        x = np.arange(10.)
        X = np.column_stack([x, x, x * 0.])
        U0 = np.full((10, 2), .5)
        U, C, hist = _reference_fit(X, 2, 2.0, 10, 1e-6, U0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            r = fit_gk(X, 2, max_iter=10, reg_covar=1e-6, seed=3, initial_memberships=U0)
        assert_allclose(r.centers, C, atol=1e-10)
        assert_allclose(r.objective_history[-1], hist[-1], rtol=1e-10, atol=1e-10)

    def test_seed_stability_anisotropic_mixture(self):
        results = {}
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    r = fit_gk(self.aniso, 2, m=2.0, seed=seed)
                results[seed] = r
                self.assertTrue(r.converged)
                self.assertTrue(np.isfinite(r.memberships).all())
                assert_allclose(r.memberships.sum(1), 1, atol=1e-12)
                self.assertTrue(np.isfinite(r.objective_history[-1]))
        a, b = results[1], results[2]
        # Two-cluster label alignment: take whichever permutation agrees best.
        diffs = [np.abs(a.memberships - b.memberships[:, perm]).max()
                 for perm in [(0, 1), (1, 0)]]
        self.assertLess(min(diffs), 1e-4)
        self.assertLess(abs(a.objective_history[-1] - b.objective_history[-1]), 1e-6)


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.X = np.vstack([rng.normal([0.0, 0.0], 0.05, (40, 2)),
                           rng.normal([10.0, 0.0], 0.05, (40, 2))])
        self.labels = np.r_[np.zeros(40, int), np.ones(40, int)]

    def test_tsne_separates_clusters_and_decreases_loss(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            r = fit_tsne(self.X, n_components=2, perplexity=20.0, max_iter=300, seed=0)
        self.assertTrue(np.all(np.isfinite(r.coordinates)))
        self.assertLess(r.final_loss, r.initial_loss)
        proj = r.coordinates @ (r.coordinates[self.labels == 1].mean(0)
                                - r.coordinates[self.labels == 0].mean(0))
        m0, m1 = proj[self.labels == 0].mean(), proj[self.labels == 1].mean()
        threshold = (m0 + m1) / 2.0
        acc = ((proj > threshold).astype(int) == self.labels).mean()
        self.assertGreater(acc, 0.85)

    def test_tsne_deterministic_given_seed(self):
        a = fit_tsne(self.X, n_components=2, perplexity=20.0, max_iter=100, seed=0)
        b = fit_tsne(self.X, n_components=2, perplexity=20.0, max_iter=100, seed=0)
        assert_allclose(a.coordinates, b.coordinates, atol=1e-12)
        self.assertLess(a.final_loss, a.initial_loss)

    def test_tsne_seeds_differ(self):
        a = fit_tsne(self.X, n_components=2, perplexity=20.0, max_iter=100, seed=0)
        b = fit_tsne(self.X, n_components=2, perplexity=20.0, max_iter=100, seed=1)
        self.assertFalse(np.allclose(a.coordinates, b.coordinates))

    def test_tsne_gradient_finite_difference(self):
        from xrf_fgk.embeddings import (_conditional_probabilities, _joint_p,
                                        _joint_q, _kl_loss, _kl_gradient,
                                        _pairwise_sq_distances)
        rng = np.random.default_rng(3)
        X = rng.normal(0.0, 1.0, (12, 3))
        d2 = _pairwise_sq_distances(X, np)
        P_per_row = _conditional_probabilities(d2, 6.0, np)
        P = _joint_p(P_per_row, 12, np)
        Y = np.random.default_rng(4).normal(0.0, 0.5, (12, 2))
        yd2 = _pairwise_sq_distances(Y, np)
        q, _ = _joint_q(Y, np)
        grad = _kl_gradient(P, q, yd2, Y, np)
        eps = 1e-5
        for i, j in [(0, 0), (5, 1), (9, 0)]:
            plus = Y.copy(); plus[i, j] += eps
            minus = Y.copy(); minus[i, j] -= eps
            loss_plus = _kl_loss(P, _joint_q(plus, np)[0], np)
            loss_minus = _kl_loss(P, _joint_q(minus, np)[0], np)
            fd = (loss_plus - loss_minus) / (2.0 * eps)
            assert_allclose(grad[i, j], fd, rtol=1e-2, atol=1e-3)

    def test_tsne_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_tsne(self.X, perplexity=90.0)
        with self.assertRaises(ValueError):
            fit_tsne(self.X[1:], n_components=0)
        with self.assertRaises(ValueError):
            fit_tsne(np.array([[np.nan, 1.0], [1.0, 1.0], [2.0, 1.0]]))

    def test_laplacian_deterministic_and_separates(self):
        a = fit_laplacian(self.X, 2)
        b = fit_laplacian(self.X, 2)
        assert_allclose(a.coordinates, b.coordinates, atol=1e-12)
        self.assertTrue(np.all(np.isfinite(a.coordinates)))
        proj = a.coordinates @ (a.coordinates[self.labels == 1].mean(0)
                                - a.coordinates[self.labels == 0].mean(0))
        m0, m1 = proj[self.labels == 0].mean(), proj[self.labels == 1].mean()
        threshold = (m0 + m1) / 2.0
        acc = ((proj > threshold).astype(int) == self.labels).mean()
        self.assertGreater(acc, 0.85)

    def test_laplacian_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_laplacian(self.X, 0)
        with self.assertRaises(ValueError):
            fit_laplacian(self.X, 2, bandwidth=0.0)
        with self.assertRaises(ValueError):
            fit_laplacian(np.zeros((6, 3)))

    def test_tsne_objective_normalized(self):
        from xrf_fgk.embeddings import _conditional_probabilities, _joint_p, _joint_q, _kl_loss, _pairwise_sq_distances
        rng = np.random.default_rng(0)
        X = rng.normal(0.0, 1.0, (30, 3))
        d2 = _pairwise_sq_distances(X, np)
        P_per_row = _conditional_probabilities(d2, 7.0, np)
        P = _joint_p(P_per_row, 30, np)
        self.assertAlmostEqual(float(P.sum()), 1.0, places=10)
        self.assertTrue(np.all(np.diag(P) == 0.0))
        self.assertAlmostEqual(float(P_per_row.sum(axis=1).mean()), 1.0, places=10)
        q, _ = _joint_q(rng.normal(0.0, 0.5, (30, 2)), np)
        self.assertAlmostEqual(float(q.sum()), 1.0, places=10)
        self.assertAlmostEqual(float(np.diag(q).sum()), 0.0, places=10)
        self.assertGreater(_kl_loss(P, q, np), 0.0)

    def test_tsne_final_loss_matches_returned_coordinates(self):
        from xrf_fgk.embeddings import _joint_q, _kl_loss, _conditional_probabilities, _joint_p, _pairwise_sq_distances
        r = fit_tsne(self.X, 2, perplexity=20.0, max_iter=30, seed=0)
        d2 = _pairwise_sq_distances(self.X, np)
        P = _joint_p(_conditional_probabilities(d2, 20.0, np), len(self.X), np)
        q, _ = _joint_q(r.coordinates, np)
        self.assertAlmostEqual(r.final_loss, _kl_loss(P, q, np), places=10)

    def test_warn_if_large_budget_logic(self):
        from xrf_fgk.embeddings import _warn_if_large
        with self.assertWarns(RuntimeWarning):
            _warn_if_large(20000, 't-SNE')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _warn_if_large(1000, 't-SNE')

    def test_tsne_numerics_across_scales(self):
        for scale in (1e-9, 1e9):
            X = np.vstack([np.random.default_rng(1).normal(0.0, scale * 0.05, (40, 2)),
                           np.random.default_rng(1).normal([10.0 * scale, 0.0], scale * 0.05, (40, 2))])
            r = fit_tsne(X, 2, perplexity=20.0, max_iter=50, seed=0)
            self.assertTrue(np.all(np.isfinite(r.coordinates)))
        with self.assertRaises(FloatingPointError):
            fit_tsne(np.ones((6, 3)), 2, perplexity=2.0, max_iter=10)

    def test_tsne_does_not_converge_during_exaggeration(self):
        # audit 2026-12-07 P1 #1: warmup phase must never report convergence;
        # defaults on a well-separated 2-cluster fixture must run past exaggeration.
        rng = np.random.default_rng(11)
        X = np.vstack([rng.normal([0, 0], .05, (100, 2)),
                       rng.normal([10, 0], .05, (100, 2))])
        r = fit_tsne(X, perplexity=20, max_iter=1000)
        self.assertGreater(r.n_iter, 50)
        self.assertLess(r.final_loss, r.initial_loss)

    def test_tsne_gaussian_affinity_regression_six_points(self):
        # audit 2026-12-07 P2 #3: the original six-point fixture must be accepted
        # at all scales (it raised FloatingPointError before the diagonal-excluded max).
        for scale in (1.0, 1e-9, 1e9):
            X = np.arange(6.)[:, None] * scale
            r = fit_tsne(X, perplexity=2.0, max_iter=10)
            self.assertTrue(np.isfinite(r.coordinates).all())
            self.assertTrue(np.isfinite(r.final_loss))

    def test_laplacian_keeps_informative_small_eigenvalue(self):
        # audit 2026-12-07 P1 #2: a connected graph with a faint but non-zero
        # informative eigenvalue must keep that direction, not drop it.
        rng = np.random.default_rng(42)
        X = np.r_[rng.normal(0, .01, (10, 1)), rng.normal(3.5, .01, (10, 1))]
        r = fit_laplacian(X, 1, bandwidth=.5)
        self.assertLess(r.eigenvalues[0], 1e-6)
        self.assertGreater(abs(r.coordinates[:10, 0].mean()
                               - r.coordinates[10:, 0].mean()), 0.4)

    def test_laplacian_rejects_empty_graph(self):
        X = np.linspace(0.0, 1000.0, 6).reshape(-1, 1)
        with self.assertRaises(ValueError):
            fit_laplacian(X, 2, bandwidth=0.001)

    def test_laplacian_rejects_isolated_nodes(self):
        X = np.array([[0., 0.], [0.1, 0.], [0., 0.1], [1000., 1000.]])
        with self.assertRaises(ValueError):
            fit_laplacian(X, 1, bandwidth=0.5)

    def test_laplacian_disconnected_graph(self):
        # two tight disconnected clusters -> 2 null directions must be dropped;
        # kept directions are genuinely non-trivial (the old [:, 1:] bug would
        # have kept the second null constant direction with eigenvalue ~0).
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0.0, 0.01, (10, 2)),
                       rng.normal(100.0, 0.01, (10, 2))])
        r = fit_laplacian(X, 2, bandwidth=0.05)
        self.assertTrue(np.all(np.isfinite(r.coordinates)))
        self.assertTrue(np.all(r.eigenvalues > 1e-3))
        for j in range(2):
            self.assertGreater(abs(r.coordinates[:10, j].mean()
                                  - r.coordinates[10:, j].mean()), 0.0)


class PCAScalingModesTests(unittest.TestCase):
    def _X(self, size=(200, 12), seed=1):
        rng = np.random.default_rng(seed)
        return np.abs(rng.normal(15., 5., size=size)) + rng.poisson(3., size=size)

    def test_channel_vs_per_spectrum_mode_differ(self):
        X = self._X()
        pca_paper = fit_pca(X, 3, normalize_channel=True)
        pca_legacy = fit_pca(X, 3, normalize_channel=False)
        self.assertTrue(pca_paper.normalize_channel)
        self.assertFalse(pca_legacy.normalize_channel)
        self.assertFalse(np.allclose(pca_paper.scores, pca_legacy.scores))

    def test_intensity_normalization_is_scale_invariant(self):
        X = self._X()
        pca = fit_pca(X, 3, normalize_intensity=True)
        self.assertTrue(pca.normalize_intensity)
        self.assertTrue(np.allclose(pca.transform(X), pca.transform(100.0 * X),
                                    rtol=1e-6, atol=1e-6))

    def test_inverse_transform_rejected_for_nonidentity_scaling(self):
        X = self._X()
        for pca in (fit_pca(X, 3, normalize_intensity=True),
                    fit_pca(X, 3, normalize_channel=False)):
            with self.assertRaises(ValueError):
                pca.inverse_transform(pca.scores)

    def test_default_path_is_channel_mode(self):
        X = self._X()
        pca = fit_pca(X, 3)
        self.assertTrue(pca.normalize_channel)
        self.assertFalse(pca.normalize_intensity)
        self.assertFalse(pca.standardize is False)
        assert_allclose(pca.transform(X), pca.scores)


class CubeScalingModesTests(unittest.TestCase):
    def test_analyze_cube_passes_flags_through(self):
        cube = np.random.default_rng(0).poisson(20, size=(4, 4, 6))
        r_paper = analyze_cube(cube, n_components=2, n_clusters=2, m=2.3, seed=0,
                               max_iter=3, normalize_channel=True)
        r_legacy = analyze_cube(cube, n_components=2, n_clusters=2, m=2.3, seed=0,
                                max_iter=3, normalize_channel=False)
        self.assertTrue(r_paper.pca.normalize_channel)
        self.assertFalse(r_legacy.pca.normalize_channel)
        self.assertFalse(np.allclose(r_paper.pca.scores, r_legacy.pca.scores))
