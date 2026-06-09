from amr_cil.reporting.summary import summarize_runs


def test_summary_reports_mean_and_sample_standard_deviation():
    summary = summarize_runs(
        [
            {
                "method": "derpp",
                "head": "fixed",
                "final_accuracy": 0.80,
                "forgetting": 0.10,
            },
            {
                "method": "derpp",
                "head": "fixed",
                "final_accuracy": 0.84,
                "forgetting": 0.08,
            },
            {
                "method": "derpp",
                "head": "fixed",
                "final_accuracy": 0.82,
                "forgetting": 0.09,
            },
        ]
    )

    row = summary.iloc[0]
    assert row["final_accuracy_mean"] == 0.82
    assert round(row["final_accuracy_std"], 4) == 0.02
    assert row["head"] == "fixed"
    assert "index" not in summary.columns
