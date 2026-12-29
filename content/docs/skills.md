---
title: "Agent Skills"
navTitle: "Agent Skills"
description: "Seven open Agent Skills for NVIDIA Blackwell: paste a raw Markdown URL to try Sleek in two minutes, audit PTX in CI/MCP, profile with nsys/ncu, run Modal B200/B300 pre-flight checks, and review CuTe DSL & CUDA Graph code."
url: "/docs/skills/"
group: "start"
weight: 12
---

Sleek publishes **seven [Agent Skills](https://agentskills.io)** under `.agents/skills/` in
[`ologan/sleek`](https://github.com/ologan/sleek/tree/main/.agents/skills), bundled version-locked inside the
`ologan-sleek` wheel and mirrored directly as raw Markdown on `ologan.com` so any coding agent can fetch them with a
single URL paste.

{{< skills-catalog >}}

## Install All Seven Skills

Choose whichever installation path fits your workflow:

### 1. From GitHub via the open Skills CLI (no Python install required)

{{< install-bar id="skills-npx-cmd" cmd="npx skills add ologan/sleek" >}}

To install a single skill rather than the full toolkit:

```bash
npx skills add ologan/sleek@sleek-quickstart
npx skills add ologan/sleek@sleek-ptx
```

### 2. From the installed `ologan-sleek` wheel (version-locked)

```bash
sleek skills install             # installs into .agents/skills/ (default)
sleek skills install --claude    # installs into .claude/skills/
sleek skills install --all       # installs into both .agents/skills/ and .claude/skills/
sleek skills install --all --global  # installs into user home (~/.agents/skills/ and ~/.claude/skills/)
```

Inspect bundled skills or print their path inside `site-packages`:

```bash
sleek skills list
sleek skills path
```

## Safety &amp; Transparency

Every skill file is plain, readable Markdown synced directly from `ologan/sleek` (BSD-3-Clause).
`sleek-quickstart` instructs the agent to run a read-only environment probe first, confirm before creating an isolated
virtual environment or installing packages, and default strictly to `$0.00` local CPU or GPU demonstrations unless you
explicitly request and approve a capped Modal run.
