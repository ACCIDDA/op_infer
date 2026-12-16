# Releases, versioned documentation and archiving

Core and provider release metadata is 0.0.3, with pre-alpha maturity.
Only implemented interfaces in the capability guide belong in the release
claims. Reserved extras and placeholder modules remain planned work.

The MIT `op-infer` core and GPL `flepimop2-op-infer` provider are separate
release units. Their respective release tags are `v0.0.3` and `flepimop2-op_infer-v0.0.3` when created.
Publish the core first: the provider requires `op_infer[study]==0.0.3`.

## GitHub source release without PyPI

A core GitHub release and its exact-tag documentation can precede PyPI. After
review, all local gates, hosted CI and merge to authoritative main, dispatch:

```shell
gh workflow run release.yaml --repo ACCIDDA/op_infer --ref main \
  --field publish-target=none --field create-github-release=true \
  --field deploy-docs=true
```

This creates the core source release and documentation; it uploads no package
to PyPI or TestPyPI and creates no separate provider release. Verify the tag,
source tree, documentation and Zenodo ingestion independently. Both distribution
publications remain separate decisions.

## PyPI and ACCIDDA ownership

Before publication, configure two distinct PyPI trusted publishers under ACCIDDA:

| Distribution | GitHub owner/repository | Workflow | Environment |
|---|---|---|---|
| `op-infer` | `ACCIDDA/op_infer` | `release.yaml` | none |
| `flepimop2-op-infer` | `ACCIDDA/op_infer` | `release-provider.yaml` | none |

A new distribution needs a pending publisher; an existing project needs its
publisher added through its management page. Confirm organizational ownership
and normalized project names. No API token belongs in the repository.
[PyPI's trusted-publisher guide](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
describes the configuration. Organization admin status alone does not configure
a project's trusted publisher.

## Review and non-publishing preflight

Run `just ci`, the relevant optional qualification jobs, `just citation`,
`just build-all-core` and `just build-all-provider`. Both release units build
wheel and source archives, validate metadata and check installed wheels.
Provider files must be absent from core archives. Core checks do not qualify
an optional sampler or device; retain the corresponding current-head CI jobs.

Both release workflows default to `publish-target=none` and no GitHub release.
For example:

```shell
gh workflow run release.yaml --repo ACCIDDA/op_infer --ref <reviewed-branch> \
  --field publish-target=none --field create-github-release=false \
  --field deploy-docs=false
```

Use `release-provider.yaml` for provider preflight, omitting `deploy-docs`.
Require independent review, local checks and green current-head CI before
merging. Production workflows require authoritative main. Publishing, tag
creation and docs deployment remain separate choices in the manual dispatch.
Verify PyPI artifacts, exact dependencies and the release-tag commit afterwards.

## Versioned documentation

Main updates only mutable `dev` documentation. A release deploys its exact tag
to an immutable version directory. Final versions update `latest`; explicit
alpha/beta/rc versions update `pre`. The initial package's pre-alpha maturity
classifier is separate from PEP 440 prerelease syntax.

Mike maintains history on `gh-pages`; the workflow uploads the complete versioned
tree to Actions Pages. The first deployment creates that branch. Subsequent
runs fetch it and refuse to overwrite an existing exact release version.
The selector uses Mike's version metadata. Verify the root redirect, `dev`, the
exact release URL and its alias before announcing a release.

## Zenodo linkage and archive verification

For a new repository linkage, enable it through the authorized maintainer's linked GitHub
account in [Zenodo's repository settings](https://help.zenodo.org/docs/vcs/enable-repository/).
Sync organization access, enable this specific public repository and verify the
active release webhook. A release workflow cannot create that account linkage.
Do not copy webhook credentials from another repository.

After a GitHub release, verify successful ingestion, the exact tag/source,
creators, version DOI and concept DOI before adding badges or claiming archival
completion. `CITATION.cff` describes the MIT core; source archives also contain
the separately licensed GPL provider, whose grant must remain explicit. Inspect
Zenodo's resulting license metadata before endorsing it. Submit the archive to
the ACCIDDA community and distinguish submission from curator acceptance.
