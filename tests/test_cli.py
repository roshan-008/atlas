from unittest.mock import patch

from typer.testing import CliRunner

from atlas.cli import app
from atlas.kernel.objects import Mission, MissionStatus
from atlas.kernel.provenance import make_provenance
from atlas.orchestrator import MissionArtifacts
from atlas.tree.report import NoveltyReport

runner = CliRunner()


def test_propose_command_runs_and_prints_report(tmp_path):
    proposal = tmp_path / "proposal.md"
    proposal.write_text("We propose X.", encoding="utf-8")
    data_dir = tmp_path / "atlas_data"

    fake_mission = Mission(
        mission_id="mission_abc",
        proposal_text="We propose X.",
        status=MissionStatus.INTAKE,
        provenance=make_provenance("system"),
    )
    fake_report = NoveltyReport(mission_id="mission_abc", atoms=())
    fake_artifacts = MissionArtifacts(mission=fake_mission, report=fake_report)

    with patch("atlas.cli.run_propose", return_value=fake_artifacts) as mock_run:
        result = runner.invoke(app, ["propose", str(proposal), "--data-dir", str(data_dir)])

    assert result.exit_code == 0
    assert "Novelty Report" in result.stdout
    assert "mission_abc" in result.stdout
    mock_run.assert_called_once()


def test_propose_command_requires_existing_file(tmp_path):
    missing = tmp_path / "does_not_exist.md"
    result = runner.invoke(app, ["propose", str(missing)])
    assert result.exit_code != 0
