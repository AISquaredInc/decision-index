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


def test_sidecar_command_tolerates_hard_wrapped_lines():
    wrapped = "hf download org/model --revision abc\n --local-dir /tmp/model && exec python /tmp/model/server.py --host\n 127.0.0.1 --port 8080"
    cmd = job_command("org/results", "http", [], "org/suite", "run", [], server_command=wrapped)
    assert "--revision abc --local-dir /tmp/model" in cmd
    assert "--host 127.0.0.1 --port 8080" in cmd
    assert "\n --local-dir" not in cmd
    assert "\n 127.0.0.1" not in cmd