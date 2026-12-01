<!-- DRAFT. Placeholders: <SECURITY_EMAIL> (the security contact is not named yet) and the response targets in "What happens after you report" (not signed off). -->

# Security policy

## Supported versions

qix has no public release yet. Security fixes go to the default branch. When releases exist, fixes
go into the latest `0.x` minor release only.

## Reporting a vulnerability

Report vulnerabilities privately. **Do not open a public issue, discussion or pull request for a
suspected vulnerability.**

Use either channel:

1. **GitHub private vulnerability reporting** (preferred):
   https://github.com/Iturintel/Inference/security/advisories/new
2. **Email**: `<SECURITY_EMAIL>` (placeholder: the address is not published yet)

Please include:

- The affected commit SHA or version.
- The component (see [Scope](#scope)) and the entry point an attacker uses: an HTTP route, a
  command-line flag, a file or an environment variable.
- A minimal reproduction: a script, a request or a file, and the command that runs it.
- What the attacker gains, and what access they need first.
- Whether you plan to publish, and when.

A report must describe a problem you reproduced. A report written by an AI tool with no
reproduction is closed. A duplicate of a known issue is credited to the first reporter only.

## What happens after you report

| Step | Meaning | Target (placeholder) |
|---|---|---|
| Acknowledged | A maintainer replies to the reporter | Within 3 business days of receipt |
| Triaged | Scope and severity are decided and sent to the reporter, with the reasoning | Within 10 business days of the acknowledgement |
| Fix in progress | A fix is developed, in private for a serious issue | A status update at least every 14 days |
| Disclosed | The GitHub security advisory is published, with a CVE where one applies | On or after the fix; 90 days after the acknowledgement at the latest, unless the reporter agrees to another date |

Reporters are credited in the advisory unless they ask not to be.

## What qix trusts today

Read [docs/user/trusted-network.md](docs/user/trusted-network.md) before you expose a port. In
short:

- The server binds `127.0.0.1` by default. Another address needs an explicit `--host`.
- The server has no authentication and no TLS of its own. Whoever reaches the port can call every
  route, unless an admission plugin adds an identity check ([docs/user/plugins.md](docs/user/plugins.md)).
- The sockets between the ranks of a multi-GPU group have no authentication. Run them on one host
  or on an isolated network.

## Scope

### In scope

- **The HTTP server**: request parsing, JSON handling, streaming, chat-template rendering and
  structured output.
- **The launcher and the Python package**: argument and environment handling, and the files qix
  writes.
- **Native modules and GPU kernels**: memory-safety bugs (an out-of-bounds read or write, a
  use-after-free, an integer overflow in a size) that an API input can reach, such as the prompt
  length, `max_tokens`, sampling parameters or the batch shape.
- **The plugin host**: loading and calling plugins named in `--plugin-config`.
- **The build**: the build files and workflows in this repository.

### Out of scope

These are not treated as vulnerabilities in qix. Some are still worth a normal bug report.

- **Untrusted model files.** Weights, tokenizers, configuration or pickled files from a source
  you do not trust. A model file can run code when it is loaded.
- **What a model says.** Prompt injection, jailbreaks, and harmful or wrong output. A chat
  template that corrupts memory or runs code in the renderer **is** in scope.
- **A deployment that ignores the trust model above.** For example, a server bound to a public
  interface with no identity check in front of it.
- **Resource use inside the configured limits.** A request that uses the GPU time or memory its
  parameters ask for.
- **Vulnerabilities in third-party code** (listed in [NOTICE](NOTICE)) that qix does not make
  reachable or worse. Report those upstream.
- **Physical and side-channel attacks on shared GPUs.**
