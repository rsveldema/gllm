# Conditions and state

A Condition selects a branch.  A branch changes the state.
A variable stores the new value.  The next Condition reads that value.

| Condition | Result |
| :--- | :--- |
| The queue is empty. | The worker waits. |
| The queue has an item. | The worker reads the item. |
