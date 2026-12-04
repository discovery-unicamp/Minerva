import subprocess
import sys
from importlib.metadata import version
from types import SimpleNamespace

from minerva.pipelines import base
from minerva.pipelines.base import Pipeline


def test_import_without_pkg_resources():
    # setuptools >= 82 no longer ships pkg_resources. A new interpreter is used
    # because minerva.pipelines is already imported in the test process.
    code = "import sys; sys.modules['pkg_resources'] = None; import minerva.pipelines"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


def test_system_info_lists_installed_packages(tmp_path):
    packages = Pipeline(log_dir=tmp_path).system_info["python"]["pip_packages"]

    assert f"torch=={version('torch')}" in packages
    assert f"lightning=={version('lightning')}" in packages


def test_installed_packages_keeps_first_occurrence(monkeypatch):
    # The same distribution may be found in more than one sys.path entry. Only
    # the first one is the version that Python imports.
    def fake_distribution(name, version):
        return SimpleNamespace(metadata={"Name": name}, version=version)

    monkeypatch.setattr(
        base,
        "distributions",
        lambda: [
            fake_distribution("Foo_Bar", "2.0"),
            fake_distribution("foo-bar", "1.0"),
            fake_distribution("other", "0.1"),
            # Broken metadata (e.g. left by an interrupted uninstall)
            fake_distribution(None, None),
        ],
    )

    assert base._installed_packages() == ["Foo_Bar==2.0", "other==0.1"]
