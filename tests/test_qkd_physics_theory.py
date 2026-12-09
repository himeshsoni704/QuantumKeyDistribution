import pytest
from qkd_research.observability_theory import (
    optical_transmission,poiss,werner_qber,werner_chsh,
    depolarized_visibility,bernoulli_kl,qber_intercept_resend,
    best_nonrandomized_binomial_alarm)


def test_werner_observational_equivalence():
    # An honest link with V=.9 and an attacked V=1 depolarized by 10% have
    # identical ideal CHSH and QBER under the Werner-only measurements.
    honest=.9
    attacked=depolarized_visibility(1,.1)
    assert attacked==pytest.approx(honest)
    assert werner_qber(attacked)==pytest.approx(werner_qber(honest))
    assert werner_chsh(attacked)==pytest.approx(werner_chsh(honest))
    assert bernoulli_kl(werner_qber(attacked),werner_qber(honest))==0


def test_qber_intercept_resend_and_optics():
    assert qber_intercept_resend(1)==pytest.approx(.25)
    assert optical_transmission(0)==1
    assert optical_transmission(50)<1
    assert sum(poiss(i,1.0) for i in range(25))==pytest.approx(1.,abs=1e-10)


def test_different_qber_higher_power_and_level():
    equal=best_nonrandomized_binomial_alarm(2000,.04,.04,.05)
    stronger=best_nonrandomized_binomial_alarm(2000,.04,.08,.05)
    assert stronger['actual_false_alarm']<=.05+1e-12
    assert stronger['attack_recall']>equal['attack_recall']
    assert stronger['kl_per_comparison']>0
    weaker=best_nonrandomized_binomial_alarm(2000,.04,.01,.05)
    assert weaker['direction']=='lower'
    assert weaker['actual_false_alarm']<=.05+1e-12
