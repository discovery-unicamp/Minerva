"""Tests for the traceability of the runs saved by `Pipeline`: the seed that is
effectively used and the git information of the code that was executed."""

import git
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


# ------------------------------- git -----------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Git repository with a single commit. The working directory is moved
    into it, because `system_info` looks for the repository from there."""
    monkeypatch.chdir(tmp_path)
    repo = git.Repo.init(tmp_path)
    actor = git.Actor("Test", "test@example.com")
    repo.index.commit("first commit", author=actor, committer=actor)
    return repo


def test_git_info_on_branch(repo):
    info = Pipeline().system_info["git"]

    assert info["branch"] == repo.active_branch.name
    assert info["commit"] == repo.head.commit.hexsha


def test_git_info_keeps_commit_with_detached_head(repo):
    commit = repo.head.commit.hexsha
    repo.git.checkout(commit)
    assert repo.head.is_detached

    info = Pipeline().system_info["git"]

    assert info["commit"] == commit
    assert info["branch"] is None
    assert info["author"] == "Test"


def test_git_info_empty_outside_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Do not look for a repository in the parents of the temporary directory
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    assert Pipeline().system_info["git"] == {}


def test_git_info_empty_for_repository_without_commits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git.Repo.init(tmp_path)

    assert Pipeline().system_info["git"] == {}
