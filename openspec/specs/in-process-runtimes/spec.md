# in-process-runtimes Specification

## Purpose

Define how users explicitly install compatible backends in the caller's Python
environment and how MLIA selects them to analyze live models in the same process.

## Requirements

### Requirement: Explicit installation
Only the explicit installer SHALL add packages to the caller environment. It SHALL
require provider opt-in, verify sources and check licences. Core SHALL resolve
against active declared requirements and request explicit, separate approval
for compatible changes to installed versions.

#### Scenario: Compatible version change
- **WHEN** an installed version must change to satisfy the combined requirements
- **THEN** the CLI or API presents each affected package and both versions before changing the environment
- **AND** only explicit approval permits replacement and refresh of affected runtime inventories

#### Scenario: No approval
- **WHEN** a change is declined, the CLI is noninteractive or an API callback is absent
- **THEN** no versions change and licence consent does not override this decision

#### Scenario: Validation failure after replacement
- **WHEN** validation of an approved installation raises an error
- **THEN** the original files and runtime inventories are restored

#### Scenario: User installs a provider
- **WHEN** the CLI or API explicitly requests in-process installation
- **THEN** missing compatible packages are installed and readiness follows validation

#### Scenario: Conflict or declined licence
- **WHEN** dependencies conflict, files collide or required consent is missing
- **THEN** existing packages remain unchanged and no new readiness is published

### Requirement: Dependency compatibility across runtimes
Providers MAY pin dependencies independently. Core SHALL isolate managed
runtime dependencies and check each requested in-process installation against
the caller's installed packages, including those from other in-process runtimes.

#### Scenario: Two in-process runtimes require incompatible versions
- **GIVEN** an installed in-process runtime requires a specific package version
- **WHEN** the user requests another in-process runtime requiring an incompatible version
- **THEN** MLIA reports the conflict without upgrading, downgrading, replacing or removing installed packages
- **AND** the existing runtime retains its installation record

#### Scenario: A managed runtime requires a different version
- **GIVEN** a package is installed in the caller's environment
- **WHEN** a managed runtime requires an incompatible version of that package
- **THEN** MLIA provisions that version in the managed environment without changing the caller's installation

### Requirement: Environment-local selection
Core SHALL resolve exact profile bindings before selecting an installation per stage.

#### Scenario: Both installations exist
- **WHEN** an exact validated in-process installation and a managed one both exist
- **THEN** the current environment uses its local installation and records the mode

#### Scenario: Different environment
- **WHEN** another virtual environment checks a file without a local receipt
- **THEN** the managed runtime remains the default

#### Scenario: Stale local record
- **WHEN** the recorded identity or installed versions no longer match
- **THEN** Core reports a configuration error without silently replacing packages

### Requirement: Live model execution
Providers MAY require in-process execution for live inputs. Core SHALL keep
live objects out of serialized requests.

#### Scenario: Uninstalled live backend
- **WHEN** a caller analyzes a live model without a matching installation
- **THEN** advice fails with explicit installation instructions before provisioning

#### Scenario: Live input identity
- **WHEN** a provider receives a live input through an in-process runtime
- **THEN** the adapter receives the original object in the caller's Python process
