from src.retention.prioritize import expected_gain, priority_level


def test_priorite():
    assert round(expected_gain(0.8, 100), 2) == 238
    assert priority_level(238) == "haute"
    assert priority_level(20) == "moyenne"
    assert priority_level(-10) == "faible"