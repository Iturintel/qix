# What is not included

The open qix engine serves one node: one process, or several copies or expert-parallel groups
behind the local node router. The parts below are not part of the open engine. Some would fill the
plugin hooks on [plugins.md](plugins.md); that page says what the plugin host loads and which
hooks the engine calls at this commit.
Others, such as the fleet router, are separate services. With none of them present, the engine
runs its built-in behaviour.

- **Multi-node serving.** Expert-parallel and lockstep groups that span hosts (the cross-host
  convoy) and the discovery of other nodes. The open engine runs its groups inside one host:
  `qix-serve` starts every rank of a group on the machine it runs on, with `MASTER_ADDR=127.0.0.1`.
  The rank sockets still read `MASTER_ADDR` ([trusted-network.md](trusted-network.md)), but nothing
  in the open engine starts, discovers or supervises a group on several hosts.
- **The fleet router.** Routing requests across several nodes. The open node router places
  requests on the copies of one host only.
- **The node router's multi-node mode.** The open router has no peers on other hosts.
- **Learned and per-node serving profiles.** Profiles grown from measurements on specific
  machines. The open engine ships starter profiles ([supported-models.md](supported-models.md)).
- **Per-tenant scheduling.** Weighted fair share across tenants, SLO classes, and per-tenant
  admission and quotas. The open scheduler has no notion of a tenant.
- **Operations providers.** Providers that fill the operations hooks of the plugin ABI.
  The open engine carries the hooks and its own builtins only.
- **The observability pack.** Per-tenant usage attribution, a flight recorder, and an external
  exporter. The open engine serves `GET /metrics` ([metrics.md](metrics.md)).
- **Accelerator integrations for other engines.** Hooks that load qix code into other inference
  engines' processes.
- **The licensed `.deb` package and its systemd units.** The package scripts, the `tnd-server` units
  and the launch scripts they run. Pages that describe them mark the passage "packaged build only".

Code for some of these parts still sits in this tree at this commit. It leaves the open tree
before the first open release. While a part is in the tree, the CMake build still builds and
installs it; [installation.md](installation.md) lists the install rules that depend on such a part.

## Packages and the system service

The open edition does ship Linux packages and a system service. The `qix` `.deb` and `.rpm` files
install with apt and dnf, and the `qix` package adds the `qix` systemd service. They are built from
`deploy/packages/` and attached to a release ([linux-packages.md](linux-packages.md); v0.1.3 is the first release that has them). They are
not the licensed package in the list above, and no file they install is a file the licensed package installs.
The one-command installer's optional `qix.service` ([install-script.md](install-script.md)) is also a
different, smaller unit and is open.
