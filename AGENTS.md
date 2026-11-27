# Workflow Learning Lab

Research objective: learn from verified workflow recovery and measure transfer to
first attempts on unseen scenarios. A functioning pipeline is not a positive
experimental result. Keep measured, proposed, and unverified claims separate.

Commands: `python3 -m pytest`; `python3 -m ruff check .`.

- Never execute model-generated Python in the host process. AppWorld execution
  uses the constrained Docker worker. Keep upstream safety checks enabled.
- No test feedback, task solutions, evaluation assertions, or verifier internals
  may enter the policy, experience writer, training data, or retrieval index.
- A recovered suffix is not a successful first attempt. Report both separately.
- Split by scenario before any data mining. Freeze evaluation IDs and seeds.
- Paired branches start from a fresh environment and replay the same prefix.
  Check observation equality; database restore alone loses interpreter state.
- Count failed runs, replay overhead, generation, and validation cost. Transport
  failures are infrastructure errors, not model failures or successful examples.
- CPU test doubles verify the harness only. Never present their scores as LLM results.
- Do not publish AppWorld protected data, tasks, traces or derived solution text.
- Keep optional model/training dependencies separate from the stdlib core.

## Scope and delivery

These defaults are adapted from [NoOverkill](https://github.com/rikfish163-rgb/nooverkill/blob/main/RULES.md). The research and execution rules above take precedence.

- Fix the requested behavior with the smallest change that covers supported use.
  Reuse existing code and validate inputs at the boundary that owns them.
  Add abstractions, flags, compatibility layers, or defenses only for a concrete
  requirement or a failure reachable through supported use. Add a checksum only
  if it replaces a materially costlier operation and changes the next action.
- Report relevant problems reachable through documented examples, public APIs,
  or real project data, including rare cases. Cite the evidence and distinguish
  a reproduced failure from one established by inspection.
- Choose a reasonable, reversible approach and proceed. Explain material
  tradeoffs. Ask when the choice materially changes scope, is hard to reverse,
  or requires approval. Continue independent work while waiting.
- Before running a check, identify the failure it can catch and how the result
  would change the work. Run checks required by the task or project. Repeat a
  completed check when a relevant change, new failure, unresolved question, or
  explicit request warrants it.
- Keep deliverables in the repository's style and describe the final behavior,
  evidence, and material limitations. Preserve measured outcomes, including
  unfavorable ones, and put unresolved issues in a dedicated section when a
  report needs one.
- For ordinary local work, assume a collaborator operating their own workspace.
  Follow the stated threat model where one exists. Investigate credible issues
  without adding defenses for hypothetical inputs, races, or deployment models
  outside supported use. If speculative hardening within scope would add
  material complexity, explain the failure mode, likelihood, and maintenance
  cost before seeking agreement. Continue the authorized work in parallel.
- Base findings on supported reachability and evidence from the implementation
  or observed behavior. Use judgment when deciding severity and repair scope.
  Complete any security, migration, compatibility, generation, validation, or
  review work explicitly required by the task or repository.

## Research execution and reporting

- Freeze scenario membership, evaluation IDs, and seeds before inspecting
  outcomes for mining, retrieval tuning, or training. Use the training split
  for those activities. Keep held-out scenarios for the frozen evaluation
  protocol and record any protocol change before interpreting comparisons.
- Keep verifier-only artifacts on the evaluation side of the boundary. Apply
  this rule to direct input and derived content in prompts, experience records,
  training exports, and retrieval documents. Use the constrained Docker worker
  for all AppWorld execution, including replay and recovery.
- For each paired comparison, initialize each branch independently, replay the
  identical prefix, and compare the observations at the branch point. Reject a
  mismatched pair as evidence of a treatment effect and account for the failed
  run. Preserve interpreter state through replay.
- Report first-attempt completion and verified suffix recovery with their own
  denominators. Record failed attempts, replay work, generation, validation,
  and transport failures so readers can reconstruct cost and coverage.
  Label harness-only results, observed LLM results, proposals, and unverified
  claims explicitly. A working harness establishes that the pipeline runs.
- Before sharing artifacts, check that outputs contain only publishable
  summaries or approved data. Keep protected AppWorld tasks, traces, and
  derived solution text out of reports and shared files.

- In reports and PRs, lead with the supported final result. Keep comparable
  metrics and denominators visible. Report weaker outcomes with the same
  precision as stronger ones and describe material caveats together.
  Keep required generated metadata and use the repository's style for
  comments, documentation, and commit messages.

## Architecture and project workflow

- Keep dependencies explicit and directed. Put shared contracts where both
  callers and implementations can import them. Wire adapters at existing entry
  points and keep clients independent of server internals.
- Validate external input at its owning boundary, then pass validated values
  through internal calls. Follow existing naming and import conventions.
  Keep logic close to its caller and extract a helper when it names a
  meaningful operation, isolates a complex boundary, or enables real reuse.
  Prefer readable early returns, idiomatic Python collections, and narrow
  exception handling. Use annotations where they clarify contracts.
- Import heavy optional models and training libraries within the feature paths
  that use them. Keep CLI startup and stdlib-only workflows usable without those
  dependencies. Keep parsing and configuration assembly synchronous and pure
  where practical. Name acquired resources before using them and document
  non-obvious invariants, compatibility constraints, and side effects.
- Update callers when changing a public CLI, API, tool schema, or stored
  format. If the repository generates clients or types for the changed
  contract, regenerate them with its documented command. Follow existing
  release, changelog, and migration conventions.
- Use the default branch for comparison and as the base for requested branches,
  worktrees, and PRs unless the task specifies another base. Follow repository
  naming conventions. In their absence, use short hyphenated branch names
  and conventional commit or PR titles with an optional scope.

## API stability and compatibility

- Preserve supported caller behavior and readability of existing data. Where
  an experimental interface policy already exists, keep routes, operation IDs,
  client names, and configuration identifiers consistently marked. Document
  stability expectations and follow the established promotion process.
- Treat HTTP routes and shipped clients or plugins according to their own
  compatibility contracts. If a shipped API move requires a deprecation
  period, document the replacement and removal timing and keep old names
  working during that period. Generate aliases when the project owns them
  through code generation. Retire experimental names according to their
  documented guarantees and update their callers.

## Tests and checks

- Use the commands at the top of this file for required project-wide checks.
  Use focused tests during iteration to exercise the affected normal entry
  point and concrete regressions. Follow applicable test guidance. Prefer
  assertions on observable behavior, minimize mocks and global state changes,
  and keep protected evaluation internals out of model-visible material.
- For a local/CI mismatch, reproduce with the project-declared command and
  pinned versions. Establish the expected runtime or target before reporting
  a tool defect. If needed, report a minimal reproduction and both outputs
  through the established process.

## Live UI, stories, and themes

Apply this section when a task touches a live UI, component story, or theme.

- Use documented service discovery, local credential retrieval, and the
  supported client-state channel. Verify the intended workspace and storage
  context before interacting with live state. Prefer attaching directly to
  the existing service when automatic setup could restart it. Report version
  incompatibility through the supported workflow.
- When attaching Playwright to a running app over CDP, use
  `chromium.connectOverCDP(endpoint, { noDefaults: true })` where the project's
  Playwright version supports it. Use an isolated context to emulate theme
  or reduced motion unless the user specifically requests live emulation.
- In requested stories, use production components with fixtures and local
  side effects. Follow existing registration and launch conventions. Expose
  the states needed to exercise the component, document controls, and add
  reset when state combinations make exploration hard. Check narrow and wide
  layouts when they exercise distinct behavior.
- Choose theme tokens by semantic role. Use feedback colors for feedback,
  control colors for control states, and action colors for actions. If an
  existing theme needs a new role, update its schema, defaults, resolution,
  and types together. Check light, dark, custom fallback, and the consumer
  when changing a public token.
- When visual evidence is required, follow the repository's PR template and
  preview format. For an existing SVG preview workflow, prefer small previews
  with theme-aware colors, no external assets or scripts, and a useful static
  state for reduced motion.

## Durable state and execution

Apply these rules when modifying an existing durable queue, event history, or
resumable runner. Use the affected workflow's documented guarantees.

- Persist new facts and reconstruct derived state from ordered history where
  possible. Put derived values in read models when consumers need them. Keep
  replay and live execution ownership explicit.
- Persist admitted work before signaling a worker. Honor admit-only modes.
  Where the store exposes atomic delivery, consume the pending item together
  with its visible delivery record. Reconcile delivered work from durable
  records and keep the inbox limited to pending items.
- Use documented operation and session identities on retry. If the operation
  promises first-admission-wins semantics, preserve the original payload,
  metadata, and delivery mode for matching retries. Detect cross-session and
  cross-type collisions. Preserve control-specific conflict handling.
- Coordinate by session when coordination is process-wide. Resolve tools,
  permissions, filesystem access, and model configuration at the actual
  execution location when execution starts. Preserve explicit workspace
  identity wherever the interface distinguishes it from implicit local work.
- Interrupt the active owner. If the API distinguishes idle known sessions
  from unknown IDs, preserve the idle no-op and reject unknown IDs at the
  boundary. Resume from stored history at the runner's documented model-call
  boundary. Distinguish a model call from the full multi-step response in
  records and accounting.
- Where process-local coordination already exists, join duplicate resumes for
  the same session, coalesce wakeups, and allow different sessions to make
  progress independently. If write-ahead claims drive recovery, release them
  when work reaches a terminal state or the user cancels it. Preserve them
  across worker shutdown or death and account for every recovery attempt.
  Claim cluster fencing or exactly-once delivery only when the implementation
  provides and verifies that guarantee.
- Where steering exists, preserve documented priority and safe delivery
  boundaries for queued inputs, compaction, and workspace moves. Reassess
  continuation after delivery and allow pending controls to be canceled or
  reprioritized as supported. When an allowance is tied to promoted input,
  reset it once per batch.
