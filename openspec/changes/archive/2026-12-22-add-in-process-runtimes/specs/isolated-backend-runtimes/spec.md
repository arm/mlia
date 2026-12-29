## MODIFIED Requirements

### Requirement: Isolated package installation
Unless an exact in-process installation is selected, Core SHALL install runtime packages and their dependencies in separate persistent
Linux environments, verify supplied wheel hashes, obtain the requested Python when
needed, and mark installations ready only after validation. Core SHALL provide
runtime support without an optional extra; migrated operations SHALL require it.

#### Scenario: First use
- **WHEN** a check selects an available runtime that is not installed
- **THEN** MLIA provisions it without installing worker dependencies in the frontend
- **AND** later checks reuse the validated environment

### Requirement: Generic supervised transport
For managed installations, Core SHALL exchange versioned JSON envelopes and files through subprocesses,
validate job identity and artifact containment, and terminate subprocess groups
on timeout or cancellation. In-process adapters SHALL retain job and artifact validation. Providers SHALL own operation payload/result semantics.

#### Scenario: Invalid worker output
- **WHEN** a worker fails or returns malformed, mismatched or invalid artifact references
- **THEN** execution fails with an MLIA error and the output is not consumed as success
