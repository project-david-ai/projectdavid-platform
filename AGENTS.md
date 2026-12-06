# Project David - Platform Engineering Instructions

## Canonical Governance

Before commencing work, retrieve, read and adhere to the
following organisation-wide policies.

### Agent Governance

gh api repos/project-david-ai/.github-private/contents/AGENTS.md --jq '.content | @base64d'

### Engineering and Design Philosophy

gh api repos/project-david-ai/.github-private/contents/docs/DESIGN_PHILOSOPHY.md --jq '.content | @base64d'

### Engineering Workflow

gh api repos/project-david-ai/.github-private/contents/docs/ENGINEERING_WORKFLOW.md --jq '.content | @base64d'

These documents are authoritative.

If any required policy cannot be accessed, notify the
maintainer before commencing implementation.

## Project Board

https://github.com/orgs/project-david-ai/projects/1

Retrieve current project state:

gh project item-list 1 --owner project-david-ai --limit 100 --format json

- Consult the board before commencing implementation.
- Respect work item ownership and dependencies.
- Work only on authorised objectives.
- Contribute justified proposals to the Backlog.
- Do not independently authorise additional work.
- Record implementation and verification evidence.

## Pull Request Governance

- Follow the canonical engineering workflow.
- Inspect the working tree before changing branches.
- Preserve existing uncommitted work.
- Use isolated worktrees when necessary.
- Create appropriately named feature branches from dev.
- Keep each branch and pull request scoped to its objective.
- Verify branch ancestry before opening a pull request.
- Stage only explicitly intended files.
- Run applicable regression tests before submission.
- Open implementation pull requests against dev.
- Request the appropriate human reviewer.
- Respect required CI checks and branch protection rules.
- Never approve your own contribution.
- Never bypass required peer review.
- Never merge without explicit authorisation.
- Never force-push protected branches.
- Never dismiss legitimate CI failures to obtain a merge.
- Follow established release automation.
- Never circumvent production deployment governance.

Inspect actual repository rulesets and required checks
rather than assuming that all repositories are identical.

## Platform Release Discipline

- Preserve established provisioning and upgrade workflows.
- Respect automated image-version propagation from Core.
- Do not introduce manual image-version changes that
  circumvent established release automation.
- Verify image and package availability before changing
  dependency versions.
- Preserve compatibility with existing deployments.
- Distinguish packaged configuration from provisioned
  runtime configuration.
- Never assume that upgrading a Python package automatically
  updates existing Docker Compose deployments.
- Never expose deployment credentials or production secrets.
- Respect production promotion and publication boundaries.

## Platform Runtime Discipline

When correcting an existing running Docker environment,
prioritise hot-patching and verification in place.

Do not initiate full rebuilds, image publication,
release pipelines or redeployment until the correction
has been demonstrated to work, unless explicitly instructed.

## Scope Discipline

Mission stated.
Mission met.
Report to the maintainer.
