import numpy as np

from scripts.benchmarks.ga_paper_setting import is_duplicate, multi_parent_crossover, update_population


def test_crossover_keeps_largest_common_groups():
    # 3 親。頂点 0-3 は (0,0,0)、頂点 4-5 は (1,1,1)、頂点 6 だけ (0,1,0)
    parents = np.array([[0, 0, 0, 0, 1, 1, 0],
                        [0, 0, 0, 0, 1, 1, 1],
                        [0, 0, 0, 0, 1, 1, 0]], np.int8)
    child = multi_parent_crossover(parents, np.random.default_rng(0))
    assert (child[:4] == 0).all()
    assert (child[4:6] == 1).all()


def test_crossover_two_identical_parents_copies_them():
    p = np.array([0, 1, 1, 0, 1], np.int8)
    child = multi_parent_crossover(np.stack([p, p]), np.random.default_rng(1))
    assert (child == p).all() or (child == 1 - p).all()


def test_duplicate_includes_complement():
    pop = np.array([[0, 1, 0, 1]], np.int8)
    assert is_duplicate(pop, np.array([1, 0, 1, 0], np.int8))
    assert not is_duplicate(pop, np.array([1, 1, 0, 1], np.int8))


def test_update_population_rules():
    pop = np.array([[0, 0, 1], [0, 1, 1]], np.int8)
    fits = np.array([5.0, 3.0])
    assert not update_population(pop, fits, np.array([1, 1, 0], np.int8), 9.0)  # 全反転は同じ解
    assert not update_population(pop, fits, np.array([0, 1, 0], np.int8), 3.0)  # 最悪と同じ値
    assert update_population(pop, fits, np.array([0, 1, 0], np.int8), 4.0)
    assert fits.tolist() == [5.0, 4.0] and pop[1].tolist() == [0, 1, 0]
