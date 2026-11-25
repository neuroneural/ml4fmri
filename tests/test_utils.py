"""utils: run_jobs, in this process and in worker processes."""
import os

import pytest

from ml4fmri.utils import run_jobs


def square(job, offset):
    return job * job + offset


def test_run_jobs_here_and_in_a_worker():
    expected = {0: 1, 1: 2, 2: 5, 3: 10}
    assert dict(run_jobs(square, range(4), {"offset": 1})) == expected
    jobs = (job for job in range(4))  # a generator works with workers too
    assert dict(run_jobs(square, jobs, {"offset": 1}, devices=[0])) == expected


def test_device_ids_count_the_visible_gpus(monkeypatch):
    """With CUDA_VISIBLE_DEVICES set, e.g. by SLURM, device 1 is the second GPU it lists."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    seen = dict(run_jobs(lambda job: os.environ["CUDA_VISIBLE_DEVICES"], [0], {}, devices=[1]))
    assert seen == {0: "5"} and os.environ["CUDA_VISIBLE_DEVICES"] == "3,5"
    with pytest.raises(ValueError, match="more GPUs than the 2"):
        list(run_jobs(square, [0], {"offset": 0}, devices=[2]))


def test_a_dead_worker_stops_the_run():
    with pytest.raises(RuntimeError, match="exit codes \\[3\\]"):
        list(run_jobs(lambda job: os._exit(3), [0, 1, 2], {}, devices=[0]))
