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


def test_a_dead_worker_stops_the_run():
    with pytest.raises(RuntimeError, match="exit codes \\[3\\]"):
        list(run_jobs(lambda job: os._exit(3), [0, 1, 2], {}, devices=[0]))
