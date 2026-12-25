# Architecture Decision Records (ADR)

Short, durable records of significant architectural choices in Qube. Each ADR captures **context**, the **decision**, **alternatives rejected**, and **consequences** so future refactors (including agent proposals) can be evaluated against intentional design.

| ID | Title | Status |
|----|-------|--------|
| [001](001-skills-orthogonal-to-routing.md) | Skills remain post-routing; sidecar does not replace CognitiveRouterV4 | Accepted |
| [002](002-merge-ranker-v2-deep-research.md) | Merge Ranker v2 — weighted post-merge ranking for deep research | Accepted |
| [003](003-evidence-convergence.md) | Evidence convergence | Accepted |
| [004](004-python-first-theme-system.md) | Python-first theme system with ThemeManager coordination | Accepted |
| 005 (planned) | EntityOccurrence + EntityNormalizer — mention/identity split | Planned — see [§21 Future evolution](../external_knowledge_platform_plan.md#future-evolution-planned--not-implemented) |
| [006](006-user-instructions-prompt-only.md) | User instructions are prompt-only, rank below Qube's hard rules, and replace Qube's soft hints on the dimensions they set | Accepted |

When adding a new ADR, use the next sequential number and link it from this index.
