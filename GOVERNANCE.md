# Sirius Governance

Sirius is a _GPU-native SQL engine_ under the [Apache-2.0 license](./LICENSE). Governance is intentionally minimal and will formalize as the project grows, with the goal of eventually moving under a neutral open source foundation.

## Roles

- **Contributors** - Anyone can open and contribute to issues and pull requests, including reviewing others' pull requests. Contributors will need approval for CI testing with all submitted PRs. See [CONTRIBUTING.md](./CONTRIBUTING.md) for more details.
- **Collaborators** - Approved contributors who approve contributions, participate in technical decisions, and help to build the Sirius community. See [COLLABORATORS.md](./COLLABORATORS.md).
- **Maintainers** - Trusted contributors who can approve and merge contributions, make technical decisions, manage the maintainer base, and enforce the [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md). They decide by lazy consensus, falling back to a majority vote of maintainers when necessary. See [MAINTAINERS.md](./MAINTAINERS.md).

## Becoming a Collaborator

1. An active contributor self-opens a [nomination issue](https://github.com/sirius-db/sirius/issues/new?template=nomination.yml) with a short rationale and links to representative work (authored issues/PRs and reviews of other PRs).
2. A nomination is approved after seven calendar days with support from at least two maintainers other than the nominator, and no unresolved objections. Maintainers can show support by commenting on the nomination issue or adding a :thumbsup: reaction to the issue itself. Objections must be posted as comments on the nomination issue.
3. On approval, a pull request adds the person to [COLLABORATORS.md](./COLLABORATORS.md) and access is granted to the [@sirius-db/sirius-collaborators](https://github.com/orgs/sirius-db/teams/sirius-collaborators) team to give `write` access to the repo (without merge).

**Signals we look for:** active contribution, quality of reviews and submitted PRs, and responsiveness to feedback.

## Becoming a Maintainer

1. An active collaborator self-opens a [nomination issue](https://github.com/sirius-db/sirius/issues/new?template=nomination.yml) with a short rationale and links to representative work (reviews and design input, not only authored PRs).
2. A nomination is approved after seven calendar days with support from at least two maintainers other than the nominator, and no unresolved objections. Maintainers can show support by commenting on the nomination issue or adding a :thumbsup: reaction to the issue itself. Objections must be posted as comments on the nomination issue.
3. On approval, a pull request adds the person to [MAINTAINERS.md](./MAINTAINERS.md) (removing them from `COLLABORATORS.md` and `@sirius-db/sirius-collaborators`) and access is granted to the [@sirius-db/sirius-maintainers](https://github.com/orgs/sirius-db/teams/sirius-maintainers) team to give `write` access to the repo (with merge).

**Signals we look for:** sustained contribution, sound judgment in review and design discussion, and reliability.

## Leaving

A collaborator or maintainer may step down by opening a pull request moving themselves to the emeritus list in [COLLABORATORS.md](./COLLABORATORS.md) or [MAINTAINERS.md](./MAINTAINERS.md). Collaborators or maintainers who have been inactive for a year may be moved to emeritus by other maintainers through a PR. Moving a collaborator or maintainer to emeritus or removing them also removes them from the associated team (`@sirius-db/sirius-collaborators` or `@sirius-db/sirius-maintainers`) and revokes their privileged access. In rare cases, such as Code of Conduct violation, a collaborator or maintainer may be removed by a majority vote of the other maintainers.
