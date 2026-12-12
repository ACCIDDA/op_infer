"""Check provider-only artifact and publication permission boundaries."""

from pathlib import Path

import yaml


def test_provider_publication_is_separate_and_guarded() -> None:
    """Provider publication requires OIDC and production default-head checks."""
    workflow = yaml.safe_load(
        Path(".github/workflows/release-provider.yaml").read_text(encoding="utf-8")
    )
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert jobs["publish-provider"]["permissions"] == {"id-token": "write"}
    steps = jobs["validate"]["steps"]
    guard = next(
        step for step in steps if step["name"].startswith("Require authoritative")
    )
    assert "inputs.publish-target == 'pypi'" in guard["if"]
    assert "inputs.create-github-release" in guard["if"]
    assert "GITHUB_REF_NAME" in guard["run"]
    assert "DEFAULT_BRANCH" in guard["run"]
    assert "git rev-parse HEAD" in guard["run"]
    build = next(
        step for step in steps if step["name"] == "Build provider release artifacts"
    )
    assert "cd flepimop2-op_infer" in build["run"]
    upload = next(
        step for step in steps if step["name"] == "Upload provider package artifacts"
    )
    assert upload["with"]["path"] == "release-dist/flepimop2_op_infer/*"
    assert "deploy-docs" not in workflow["on"]["workflow_dispatch"]["inputs"]
    assert jobs["create-github-release"]["needs"] == ["validate", "publish-provider"]


def test_release_docs_permissions_and_existing_tag_guard() -> None:
    """Reusable docs inherit required permissions; tag checks precede publishing."""
    for name in ("release.yaml", "release-provider.yaml"):
        workflow = yaml.safe_load(
            Path(".github/workflows", name).read_text(encoding="utf-8")
        )
        steps = workflow["jobs"]["validate"]["steps"]
        guard = next(
            step
            for step in steps
            if step["name"] == "Verify existing release tag source"
        )
        assert "^{commit}" in guard["run"]
        assert "GITHUB_SHA" in guard["run"]
        assert "exit 1" in guard["run"]
        if name == "release.yaml":
            permissions = workflow["jobs"]["deploy-docs"]["permissions"]
            docs = yaml.safe_load(
                Path(".github/workflows/docs-pages.yml").read_text(encoding="utf-8")
            )
            # GitHub validates even conditionally skipped reusable jobs at startup.
            assert permissions == docs["jobs"]["deploy"]["permissions"]
