# Sirius Governance

Sirius is a _GPU-native SQL engine_ under the [Apache-2.0 license](./LICENSE). Governance is intentionally minimal and will formalize as the project grows, with the goal of eventually moving under a neutral open source foundation.

## Roles

- **Contributors** - Anyone can open and contribute to issues and pull requests, including reviewing others' pull requests. Contributors will need approval for CI testing with all submitted PRs. See [CONTRIBUTING.md](./CONTRIBUTING.md) for more details.
- **Collaborators** - Select contributors who can approve contributions, participate in technical decisions, and help to build the Sirius community. See [COLLABORATORS.md](./COLLABORATORS.md).
- **Maintainers** - Trusted contributors who can approve and merge contributions, make technical decisions, manage the maintainer base, and enforce the [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md). They decide by lazy consensus, falling back to a majority vote of maintainers when necessary. See [MAINTAINERS.md](./MAINTAINERS.md).

## Becoming a Collaborator

1. An active contributor self-opens a [nomination issue](https://github.com/sirius-db/sirius/issues/new?template=nomination.yml) with a short rationale and links to representative work (authored issues/PRs and reviews of other PRs).
2. A nomination is approved using the Sirius **approval process** process.
3. On approval, a pull request adds the person to [COLLABORATORS.md](./COLLABORATORS.md) and access is granted to the [@sirius-db/sirius-collaborators](https://github.com/orgs/sirius-db/teams/sirius-collaborators) team to give `write` access to the repo (without merge).

**Signals we look for:** active contribution, quality of reviews and submitted PRs, and responsiveness to feedback.

## Becoming a Maintainer

1. An active collaborator self-opens a [nomination issue](https://github.com/sirius-db/sirius/issues/new?template=nomination.yml) with a short rationale and links to representative work (reviews and design input, not only authored PRs).
2. A nomination is approved using the Sirius **approval process** process.
3. On approval, a pull request adds the person to [MAINTAINERS.md](./MAINTAINERS.md) (removing them from `COLLABORATORS.md` and `@sirius-db/sirius-collaborators`) and access is granted to the [@sirius-db/sirius-maintainers](https://github.com/orgs/sirius-db/teams/sirius-maintainers) team to give `write` access to the repo (with merge).

**Signals we look for:** sustained contribution, sound judgment in review and design discussion, and reliability.

## Leaving

A collaborator or maintainer may step down by opening a pull request moving themselves to the emeritus list in [COLLABORATORS.md](./COLLABORATORS.md) or [MAINTAINERS.md](./MAINTAINERS.md). Collaborators or maintainers who have been inactive for a year may be moved to emeritus with the vote of existing maintainers. Paralleling the nomination process, an issue should be opened detailing the motivation and evidence for the proposed emeritus change. Emeritus changes are approved using the Sirius **approval process**.

Moving a collaborator or maintainer to emeritus or removing them also removes them from the associated team (`@sirius-db/sirius-collaborators` or `@sirius-db/sirius-maintainers`) and revokes their privileged access. In rare cases, such as Code of Conduct violation, a collaborator or maintainer may be removed by a majority vote of the other maintainers.

## Approval process

In Sirius, only maintainer votes are binding on governance changes (e.g. nominations, emeritus, process, etc.). These proposals can be submitted via discussions, issues and/or PRs using the following process:

1. Proposals are opened with a description of the change along with alternatives, considerations and supporting evidence for the team to review.
2. Once ready for approval, the author mentions `@sirius-db/sirius-maintainers` to start the review process from maintainers.
2. Maintainers have seven calendars from the mention to review the proposal and either support or object to the proposal:
    - Support can be shown by a supporting comment or reacting with a :thumbsup: to the proposal.
    - Objections must be posted as comments to the proposal, and be open to discussion with other maintainers to resolve.
3. After seven days, the proposal is reviewed to determine approval:
    - **Approved** - if there are no objections and at least two maintainers supporting.
    - **Unresolved** - if there are unresolved objections then the proposal approval is decided by a two-thirds majority of maintainers voting for or against the proposal. A new comment asking for a vote from maintainers with a `@sirius-db/sirius-maintainers` mention starts this vote. Maintainers react :thumbsup: or :thumbsdown: to this unresolved vote request. At least one third of maintainers need to participate, and the outcome after seven determines if the proposal is approved. If there is a tie, a tie breaking vote will be asked for by a random maintainer who has not participated in this vote.
