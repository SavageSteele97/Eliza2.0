# Integrated turn architecture

Each user turn enters one pipeline:

1. The ELIZA script engine scans input and emits candidate replies from its script's decomposition and reassembly rules.
2. Persistent memory supplies matching facts. Explicit /remember subject | predicate | value commands add facts; /recall retrieves them; /correct original input | preferred response stores corrections.
3. If a trained from-scratch checkpoint is supplied, the neural model scores only the script-generated candidates, conditioned on recent dialogue and retrieved facts.
4. The selected candidate is returned and stored in conversation history.

Without a checkpoint, deterministic ELIZA behavior remains active. A random, untrained model is never used to make decisions.

The current script parser is incomplete. It does not yet implement all 1966 features, including NEWKEY, PRE, synonym-list wildcards, and the original four-turn MEMORY mechanism. SQLite memory is a modern additional feature, not a claim that the historical MEMORY operator has been reproduced. The included tape.200 is a starter script, not the complete original DOCTOR script.
