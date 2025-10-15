#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import array_calculus as ac

def test_init():
    """tests to make sure that all inputs give correct outputs"""
    
    d = ac.Domain((0,10),3)

    assert d.n == 3
    assert d.bounds == (0,10)
    assert d.D is none
    assert d.fs == {}

    x_test = np.linspace(0, 10, 3)
    np.testing.assert_allclose(d.x, x_test)

    dx_expected = x_test[1] - x_test[0]
    np.testing.assert_allclose(d.dx, dx_expected)


def test_init():
    """tests to make sure that all inputs give correct outputs"""

    d = ac.Domain((0, 10), 3)

    assert d.n == 3
    assert d.bounds == (0, 10)
    assert d.D is None
    assert d.fs == {}

    x_test = np.linspace(0, 10, 3)
    np.testing.assert_allclose(d.x, x_test)

    dx_expected = x_test[1] - x_test[0]
    np.testing.assert_allclose(d.dx, dx_expected)


def test_sample():
    """tests sampling a function and storing it"""

    d = ac.Domain((0, np.pi), 5)
    f = np.sin


    f_approx, f_ref = d.sample(f, label="sin")

    
    np.testing.assert_allclose(f_approx, np.sin(d.x))
    assert f_ref is f

    
    assert "sin" in d.fs
    stored_f_approx, stored_f = d.fs["sin"]
    np.testing.assert_allclose(stored_f_approx, np.sin(d.x))
    assert stored_f is f

    
    d2 = ac.Domain((0, np.pi), 5)
    d2.sample(np.cos)
    assert d2.fs == {}  


def test_gradient_matrix():
    """tests construction of derivative matrix"""

    d = ac.Domain((0, 1), 5)
    D = d.gradient()

    dx = d.dx
    
    assert D.shape == (5, 5)

    
    np.testing.assert_allclose(D[0, 0], -1 / dx)
    np.testing.assert_allclose(D[0, 1], 1 / dx)
    np.testing.assert_allclose(D[-1, -2], -1 / dx)
    np.testing.assert_allclose(D[-1, -1], 1 / dx)

    
    np.testing.assert_allclose(D[2, 1], -1 / (2 * dx))
    np.testing.assert_allclose(D[2, 3], 1 / (2 * dx))


def test_gradient_reuse_and_regen():
    """tests that gradient is cached unless regen=True"""

    d = ac.Domain((0, 1), 4)
    D1 = d.gradient()
    D2 = d.gradient()
    assert D1 is D2  

    D3 = d.gradient(regen=True)
    assert D3 is d.D
    assert not np.shares_memory(D1, D3) 


def test_gradient_accuracy():
    """tests that numeric derivative approximates analytic derivative"""

    d = ac.Domain((0, 2), 400)
    f = lambda x: x**2
    f_approx, _ = d.sample(f)
    D = d.gradient()
    df_numeric = D @ f_approx
    df_exact = 2 * d.x


    np.testing.assert_allclose(df_numeric, df_exact, atol=1e-2)


def test_resample():
    """tests that resampling updates n, x, dx, D, and fs correctly"""

    d = ac.Domain((0, np.pi), 10)
    d.sample(np.sin, label="sin")

    old_x = d.x.copy()
    old_n = d.n

    d.resample(20)


    assert d.n == 20
    assert len(d.x) == 20
    assert not np.array_equal(old_x, d.x)
    np.testing.assert_allclose(d.dx, d.x[1] - d.x[0])

    assert "sin" in d.fs
    f_approx, f_ref = d.fs["sin"]
    assert f_ref is np.sin
    np.testing.assert_allclose(f_approx, np.sin(d.x))

    
    assert d.D.shape == (20, 20)


def test_dummy():
    """dummy test to make sure pytest is running"""
    assert True
