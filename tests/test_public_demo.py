from bench.public_demo import run_demo


def test_public_demo_generates_result_pack(tmp_path):
    summary = run_demo(out_dir=tmp_path / "demo", query="retrieval augmented generation")

    assert summary.status == "SUCCEEDED"
    assert summary.candidate_count == 5
    assert summary.knowledge_items == 5
    assert summary.knowledge_coverage == 1.0
    assert (tmp_path / "demo" / "workflow_report.md").exists()
    assert (tmp_path / "demo" / "social_posts.md").exists()
    assert (tmp_path / "demo" / "workflow_status.svg").exists()
    assert (tmp_path / "demo" / "atlas-dashboard.html").exists()
