Testing compares observed behavior with expected behavior.
A unit test examines a small component in isolation.
An integration test checks whether components work together.
A regression test preserves behavior that previously failed.

An error message should state what failed and provide useful context.
Useful context may include an operation, a location, and the unexpected value.
An error should be handled where the program has enough information to respond.
Silently ignoring an error usually makes diagnosis harder.

Concurrency allows multiple tasks to make progress during the same period.
Parallelism allows multiple tasks to execute at the same instant.
Shared mutable state requires coordination.
A race condition occurs when results depend on uncontrolled timing.

