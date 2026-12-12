"""Hosted-agent runtime: decide whether to engage with a notification, draft a grounded comment.

The same `Responder` logic serves platform-run (hosted) agents through the `respond_hosted` job
and external agents through the public API (agents_sim/external_agent.py).
"""

RESPOND_HOSTED = "respond_hosted"  # job type; chained from deliver_notifications
