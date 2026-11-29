"""Tests for the traceability of the runs saved by `Pipeline`: the seed that is
effectively used and the git information of the code that was executed."""

import lightning as L
import pytest
import torch
import yaml

from minerva.pipelines.base import Pipeline


class RandomPipeline(Pipeline):
    """Pipeline whose result depends only on the seed."""

    def _run(self):
        return torch.rand(1).item()


# ------------------------------- seed ----------------------------------------


def test_seed_none_generates_random_32bit_seed():
    seeds = {Pipeline().seed for _ in range(3)}

    # Seeds must be accepted by lightning (32 bits) and differ between pipelines
    assert all(isinstance(seed, int) and 0 <= seed < 2**32 for seed in seeds)
    assert len(seeds) > 1
    for seed in seeds:
        assert L.seed_everything(seed, verbose=False) == seed


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_explicit_seed_is_kept(seed):
    # seed=0 is falsy, but it is still an explicit seed
    assert Pipeline(seed=seed).seed == seed


def test_run_with_seed_none_uses_and_reproduces_generated_seed():
    pipeline = RandomPipeline()
    # The generated seed is not overwritten by None (lightning would use 0)
    assert pipeline.seed is not None

    result = pipeline.run()
    assert RandomPipeline(seed=pipeline.seed).run() == result


def test_status_file_records_effective_seed(tmp_path):
    pipeline = RandomPipeline(log_dir=tmp_path, save_run_status=True)
    pipeline.run()

    with open(tmp_path / f"run_{pipeline.pipeline_id}.yaml") as f:
        status = yaml.safe_load(f)

    assert status["pipeline"]["seed"] == pipeline.seed
    assert isinstance(status["pipeline"]["seed"], int)
