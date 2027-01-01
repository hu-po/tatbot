---
summary: How to contribute technical and artistic work to Tatbot
tags: [contributing, workflow]
updated: 2026-11-23
audience: [dev, artist, contributor]
---

# Contributing

Contributions should be small, testable, and clear about whether they affect
software, a data format, or an experiment.

## Before editing

- Search for an existing interface or schema before adding a duplicate.
- Keep generated files tied to their generator.
- Keep private deployment details and raw experiment evidence out of public
  documentation.
- For an [interlock](safety.md), keep the fail-closed behavior and test it without an arm.

## Submit a change

```bash
scripts/check
git diff --check
```

Use Conventional Commits with a component tag (e.g., `feat(ros):`, `fix(visiond):`). Explain the measured
behavior, test command, and any remaining uncertainty in the change description.

## Art and data

Artists can contribute licensed source artwork (PNG or JPEG) and placement
examples using the public [design format](design-format.md). Do not commit personal data, private
recordings, credentials, or consent records.

## Hardware work

Hardware access is not required for a public contribution. If a change needs a
powered evaluation, keep its acceptance record in the private engineering
tree and publish only the reproducible software contract.
