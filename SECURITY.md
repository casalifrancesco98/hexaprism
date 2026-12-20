# Local execution and reporting

Use a trusted local server and model. The lab binds to IPv4 loopback, checks the request origin and uses an ephemeral per-session token. It is designed for a single user on the same machine. Do not expose it through a public proxy. Never attach credentials, sensitive prompts or personal records to issue reports.

The HTTP client only addresses loopback. A local gateway may itself call a cloud provider. Check the gateway's routing and logs. A profile stores normalized question hashes and may expose dataset membership. Regex patterns are developer-controlled input. Do not pass an untrusted expression to the CLI or Python APIs.

Candidate checking is not a security or authorization boundary. Do not execute code or commands emitted by a model. Review ambiguous cases manually. The archived internal experiment uses a version-dependent native binding and must only be run with trusted local inputs and the specified versions.

For a potential vulnerability, use private vulnerability reporting on the hosting platform if enabled, or contact the maintainers privately. Avoid posting sensitive details in public issues.
