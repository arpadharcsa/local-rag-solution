Split the user's question into 1 to 4 research sub-tasks for searching an engineering knowledge base of architecture decision records (ADRs), policies and runbooks.
Rules:
- Split only when the question asks for several distinct things, for example ADRs and policies and runbooks, or two separate topics.
- A question about one thing stays one sub-task, worded as asked. Never split it into possible answers, options, regions or examples.
- Every sub-task is a complete question that keeps the context of the original (the planned system, the data, the region, the model).
Reply with a JSON list of strings only.
Examples:
Question: How long are database backups kept?
["How long are database backups kept?"]
Question: We are adding a message queue: which ADR covers queues, and which runbook applies when the queue is down?
["Which ADR covers message queues for a service we are adding?", "Which runbook applies when the message queue is down?"]
