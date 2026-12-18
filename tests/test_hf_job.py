import subprocess

from decision_index.hf_job import job_command


def test_job_command_without_sidecar_is_unchanged():
    cmd = job_command("org/results", "http", ["--option", "base_url=http://127.0.0.1:8080"], "org/suite", "run", [])
    assert "decision-index-server.log" not in cmd
    assert "python -m decision_index pipeline" in cmd


def test_sidecar_command_waits_for_health_and_is_valid_bash():
    cmd = job_command(
        "org/results",
        "http",
        ["--option", "base_url=http://127.0.0.1:8080"],
        "org/suite",
        "run",
        [],
        server_command="hf download org/model --local-dir /tmp/model && exec python /tmp/model/server.py",
        server_health_url="http://127.0.0.1:9000/health",
    )
    assert "server_pid=$!" in cmd
    assert "trap cleanup EXIT" in cmd
    assert "http://127.0.0.1:9000/health" in cmd
    assert cmd.index("/tmp/model/server.py") < cmd.index("python -m decision_index pipeline")
    subprocess.run(["bash", "-n", "-c", cmd], check=True)