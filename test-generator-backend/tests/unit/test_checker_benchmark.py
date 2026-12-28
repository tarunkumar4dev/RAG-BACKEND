import pytest

from scripts.checker_benchmark import benchmark


def sample(**overrides):
    return {
        "paper": "p",
        "version": 2,
        "run": 1,
        "copy": "x",
        "teacher_approved": True,
        "truth": {
            "A": {"marks": 1, "max": 1, "equivalence": "a"},
            "B": {"marks": 0, "max": 1},
        },
        "scores": {"A": 0, "B": 1},
        "labels": {"A": {"mapping": True, "feedback": False}},
        **overrides,
    }


def test_cancelling_errors_do_not_look_correct():
    metrics = benchmark([sample()])
    assert metrics["paper"]["exact"] == 1
    q = metrics["question"]
    assert q["mae"] == 1 and q["false_deductions"] == q["false_awards"] == 1
    assert metrics["labels"]["mapping"]["rate"] == 1
    assert metrics["labels"]["feedback"]["rate"] == 0
    assert metrics["labels"]["reference"] == {"n": 0, "rate": None}


def test_compare_equivalence_and_repeatability_only_inside_same_version():
    metrics = benchmark(
        [
            sample(),
            sample(copy="y", scores={"A": 1, "B": 0}),
            sample(run=2),
            sample(version=3, scores={"A": 1, "B": 0}),
            sample(copy="z", scores={"A": None}),
            sample(copy="w", failed=True),
        ]
    )
    assert metrics["repeatability"] == {"pairs": 2, "agreement": 1}
    assert metrics["equivalent_answers"] == {"pairs": 1, "agreement": 0}
    assert metrics["ranking"] == {"pairs": 1, "agreement": 1}
    assert metrics["failed"] == 1 and metrics["unscored_questions"] == 2
    assert metrics["paper"]["count"] == 4 and metrics["mean_inr"] is None


@pytest.mark.parametrize(
    "bad",
    [
        sample(teacher_approved=False),
        sample(scores={"A": 2}),
        sample(scores={"C": 1}),
        sample(seconds=float("nan")),
        sample(labels={"A": {"mapping": 1}}),
    ],
)
def test_invalid_ground_truth_is_rejected(bad):
    with pytest.raises(ValueError):
        benchmark([bad])
