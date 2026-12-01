#!/usr/bin/env bash
# Contract checks for the dpkg-buildpackage path (debian/), which E0 proved is
# the one that produces the shipped package. The similarly named
# tests/integration/test_deb_package.sh covers the CPack path and asserts
# CPACK_DEBIAN_PACKAGE_* / scripts/deb/*; it is untouched and not a release gate.
#
# THREE TIERS, AND THIS SCRIPT IS THE FIRST TWO.
#
#   source   (no arguments)  What debian/ and scripts/systemd/ say. No build, no
#                            root, no network. This is what CI and a laptop run.
#   archive  (one .deb path) What the built package actually carries: payload,
#                            control metadata, declared dependencies. Reads the
#                            archive with dpkg-deb; still no root and no install.
#   lifecycle                Unattended install, systemd start, a served request.
#                            Not here -- those need a box, and they are the VM
#                            gates.
#
# The source tier alone cannot see a file that debian/rules installs but the
# build drops, which is why the archive tier exists and why it takes the real
# artifact rather than trusting the makefile.
#
# usage: test_deb_dpkg_contract.sh [path/to/tensor-native-driver_*.deb]
set -uo pipefail

DEB=""
case "$#" in
  0) ;;
  1) DEB="$1" ;;
  *) echo "usage: $0 [path/to/tensor-native-driver_*.deb]" >&2; exit 2 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$REPO_ROOT/debian"
S="$REPO_ROOT/scripts/systemd"

fails=0
ok()  { echo "PASS: $1"; }
bad() { echo "FAIL: $1" >&2; fails=$((fails + 1)); }

has()  { grep -qF -- "$2" "$1"; }
hasre(){ grep -qE -- "$2" "$1"; }

for f in "$D/rules" "$D/control" "$D/postinst" "$D/prerm" "$D/postrm" \
         "$S/tnd-metrics-sidecar.service" "$S/tnd-metrics-sidecar.env" \
         "$S/tnd-metrics-sidecar-tp.service" \
         "$S/tnd-server.service.in"; do
  [ -f "$f" ] || { bad "missing $f"; }
done
[ "$fails" -eq 0 ] || { echo "aborting: required files missing" >&2; exit 1; }

# --- shell syntax of every maintainer script -------------------------------
for f in postinst prerm postrm; do
  if sh -n "$D/$f" 2>/dev/null; then ok "debian/$f parses"; else bad "debian/$f has a syntax error"; fi
done

# --- #DEBHELPER# present and at top level ---------------------------------
# The token must sit outside the `$1` guards: debhelper snippets do their own
# dispatch, and a token nested inside `if [ "$1" = configure ]` would never run
# for the other actions.
for f in postinst prerm postrm; do
  if has "$D/$f" '#DEBHELPER#'; then
    ok "debian/$f carries #DEBHELPER#"
    # Top level == zero leading whitespace.
    if hasre "$D/$f" '^#DEBHELPER#$'; then
      ok "debian/$f #DEBHELPER# is at top level"
    else
      bad "debian/$f #DEBHELPER# is indented (nested in a guard)"
    fi
  else
    bad "debian/$f is missing #DEBHELPER#"
  fi
done

# prerm must stop units BEFORE the DKMS/preload teardown, so the token precedes
# the remove guard.
tok_line=$(grep -n '^#DEBHELPER#$' "$D/prerm" | head -1 | cut -d: -f1)
rm_line=$(grep -n 'if \[ "\$1" = "remove" \]' "$D/prerm" | head -1 | cut -d: -f1)
if [ -n "$tok_line" ] && [ -n "$rm_line" ] && [ "$tok_line" -lt "$rm_line" ]; then
  ok "prerm stops units before the remove guard"
else
  bad "prerm #DEBHELPER# is not before the remove guard ($tok_line vs $rm_line)"
fi

# --- dh_installsystemd: installed, never started or enabled ---------------
if hasre "$D/rules" '^override_dh_installsystemd:'; then
  ok "rules overrides dh_installsystemd"
else
  bad "rules has no override_dh_installsystemd"
fi
for unit in tnd-server tnd-metrics-sidecar tnd-metrics-sidecar-tp; do
  if hasre "$D/rules" "dh_installsystemd.*--name=$unit"; then
    ok "dh_installsystemd handles $unit"
  else
    bad "dh_installsystemd does not handle $unit"
  fi
done
for flag in --no-start --no-enable --no-stop-on-upgrade; do
  n=$(grep -c -- "dh_installsystemd.*$flag" "$D/rules")
  if [ "$n" -ge 2 ]; then
    ok "both units pass $flag"
  else
    bad "$flag appears on $n dh_installsystemd line(s), expected 2"
  fi
done

# --- payload: unit + env conffile installed by rules ---------------------
if hasre "$D/rules" 'tnd-metrics-sidecar\.service'; then
  ok "rules installs the sidecar unit"
else
  bad "rules does not install the sidecar unit"
fi
if hasre "$D/rules" 'lib/systemd/system/tnd-metrics-sidecar-tp\.service'; then
  ok "rules installs the tensor-parallel sidecar unit"
else
  bad "rules does not install the tensor-parallel sidecar unit"
fi
if hasre "$D/rules" 'etc/tnd/metrics-sidecar\.env'; then
  ok "rules installs the env conffile at /etc/tnd/metrics-sidecar.env"
else
  bad "rules does not install the env conffile"
fi
# E0 proved dh_installdeb auto-detects conffiles under compat 13, so a
# *.conffiles file must NOT be added.
if ls "$D"/*.conffiles >/dev/null 2>&1; then
  bad "a debian/*.conffiles file exists; auto-detection makes it unnecessary"
else
  ok "no debian/*.conffiles file (auto-detection)"
fi

# --- Depends: adduser, required by the postinst identity block ----------
if hasre "$D/control" '^ adduser,'; then
  ok "control Depends on adduser"
else
  bad "control does not Depend on adduser"
fi

# --- the dead unit calls E0 proved were never in the payload ------------
for unit in tnd.service tnd-hugepages.service; do
  if grep -qE "systemctl (enable|start) $unit" "$D/postinst"; then
    bad "postinst still enables/starts $unit (absent from the payload)"
  else
    ok "postinst does not enable/start $unit"
  fi
  if grep -qE "systemctl (stop|disable) $unit" "$D/prerm"; then
    bad "prerm still stops/disables $unit (absent from the payload)"
  else
    ok "prerm does not stop/disable $unit"
  fi
done

# --- identity: validate before mutate, and never root ------------------
if hasre "$D/postinst" 'addgroup --system tnd-metrics'; then
  ok "postinst creates the tnd-metrics system group"
else
  bad "postinst does not create the tnd-metrics group"
fi
if hasre "$D/postinst" 'adduser --system .*--home /nonexistent'; then
  ok "postinst creates tnd-metrics with home /nonexistent"
else
  bad "postinst does not pin the home to /nonexistent"
fi
if hasre "$D/postinst" '\-\-shell /usr/sbin/nologin'; then
  ok "postinst gives tnd-metrics no interactive shell"
else
  bad "postinst does not set a nologin shell"
fi
# Validation has to precede creation, or a failing path has already mutated the
# system.
first_check=$(grep -n 'refusing to use it' "$D/postinst" | head -1 | cut -d: -f1)
first_create=$(grep -n 'addgroup --system tnd-metrics' "$D/postinst" | head -1 | cut -d: -f1)
if [ -n "$first_check" ] && [ -n "$first_create" ] && [ "$first_check" -lt "$first_create" ]; then
  ok "postinst validates existing objects before creating any"
else
  bad "postinst creates before validating ($first_check vs $first_create)"
fi
for guard in 'uid 0 or gid 0' 'primary group is not' 'interactive shell' \
             'home must be exactly /nonexistent' '/nonexistent exists'; do
  if has "$D/postinst" "$guard"; then
    ok "postinst rejects: $guard"
  else
    bad "postinst has no rejection for: $guard"
  fi
done
# A dangling symlink is not caught by -e alone.
if hasre "$D/postinst" '\! -L /nonexistent'; then
  ok "postinst tests /nonexistent for a dangling symlink"
else
  bad "postinst does not test /nonexistent with -L"
fi
if hasre "$D/postinst" 'chown root:tnd-metrics /etc/tnd/metrics-sidecar\.env'; then
  ok "postinst fixes conffile ownership to root:tnd-metrics"
else
  bad "postinst does not chown the conffile"
fi
if hasre "$D/postinst" 'chmod 0640 /etc/tnd/metrics-sidecar\.env'; then
  ok "postinst sets the conffile mode to 0640"
else
  bad "postinst does not chmod the conffile to 0640"
fi

# --- purge removes only what the package created ---------------------
if grep -qE 'rm -rf /etc/tnd/?$|rm -rf /var/log/tnd/?$' "$D/postrm"; then
  bad "postrm still recursively deletes an operator-visible directory"
else
  ok "postrm performs no recursive delete of /etc/tnd or /var/log/tnd"
fi
for f in /etc/tnd/metrics-sidecar.env /etc/tnd/active_abi /etc/tnd/accel_verdict \
         /var/log/tnd/health.log; do
  if has "$D/postrm" "$f"; then
    ok "postrm removes $f by name"
  else
    bad "postrm does not remove $f"
  fi
done
for dir in /etc/tnd /var/log/tnd; do
  if hasre "$D/postrm" "rmdir $dir"; then
    ok "postrm rmdirs $dir (only when empty)"
  else
    bad "postrm does not rmdir $dir"
  fi
done
# The account must survive purge: an administrator may have reused the identity.
if grep -qE '(deluser|delgroup|userdel|groupdel).*tnd-metrics' "$D/postrm" "$D/prerm"; then
  bad "a maintainer script deletes the tnd-metrics account"
else
  ok "the tnd-metrics account survives remove and purge"
fi

# --- the configurator: installed, declared, advertised ---------------
# CPack ships no tnd-* operator binary, so debian/rules is the only route that
# puts this on a box.
if hasre "$D/rules" 'install -m 0755 .*scripts/deb/tnd-configure .*/usr/bin/tnd-configure'; then
  ok "rules installs tnd-configure into /usr/bin"
else
  bad "rules does not install tnd-configure"
fi
# The registry is YAML and the parser is not in the stock python3 that the rest
# of this package depends on.
# Trailing comma tolerated: python3-yaml stopped being the last entry when
# develop added python3-numpy after it, and the position in the list is not
# what this asserts.
if hasre "$D/control" '^ python3-yaml,?$'; then
  ok "control Depends on python3-yaml"
else
  bad "control does not Depend on python3-yaml"
fi
# The CPack route is not the supported one and ships no tnd-* operator binary,
# but it DOES ship python/tnd wholesale -- so without this it would carry a
# registry it cannot parse. Asserted here rather than in the CPack contract
# test because this file is the one that runs; declaring both dependencies and
# testing only one is how the second silently goes missing.
if hasre "$REPO_ROOT/CMakeLists.txt" 'CPACK_DEBIAN_PACKAGE_DEPENDS.*python3-yaml'; then
  ok "CPACK_DEBIAN_PACKAGE_DEPENDS lists python3-yaml"
else
  bad "CPACK_DEBIAN_PACKAGE_DEPENDS does not list python3-yaml"
fi
# Everything about the prompt gate is read from the CONFIGURATION BLOCK ALONE.
# A file-wide grep cannot witness these guards: postinst carries an unrelated
# `[ -z "${DPKG_ROOT:-}" ]` in its systemd section, and that one line satisfied
# the DPKG_ROOT assertion even for a postinst with no gate at all.
GATE_SRC=$(mktemp)
awk '
  /if \[ -x \/usr\/bin\/tnd-configure \]/ { inblk = 1 }
  inblk {
    print
    depth += gsub(/; then/, "; then")
    if ($0 ~ /^[[:space:]]*fi[[:space:]]*$/) { depth--; if (depth == 0) exit }
  }' "$D/postinst" > "$GATE_SRC"
if [ -s "$GATE_SRC" ]; then
  ok "postinst carries a tnd-configure block"
else
  bad "postinst has no tnd-configure block at all"
fi
# The offer must be CAPTURED and gated on, not merely printed: a postinst that
# calls --print-hint unconditionally advertises and never asks, which is the
# behaviour this contract replaced.
if hasre "$GATE_SRC" 'tnd_offer=\$\(/usr/bin/tnd-configure --print-hint'; then
  ok "postinst asks tnd-configure what there is to offer"
else
  bad "postinst does not capture the offer (an unconditional hint?)"
fi
# Neither call may fail an install: postinst runs under `set -e`, and an
# operator who cancels the menu has not broken anything.
if hasre "$GATE_SRC" 'tnd-configure --print-hint 2>/dev/null \|\| true'; then
  ok "the offer cannot fail the install"
else
  bad "the postinst offer is not guarded with || true"
fi
if hasre "$GATE_SRC" '/usr/bin/tnd-configure \|\| true'; then
  ok "a cancelled menu cannot fail the install"
else
  bad "the postinst menu call is not guarded with || true"
fi
if hasre "$D/postinst" '\[ -x /usr/bin/tnd-configure \]'; then
  ok "postinst tests for tnd-configure before calling it"
else
  bad "postinst calls tnd-configure without checking it is present"
fi
# postinst prompts on a fresh install at a terminal and nowhere else. Every
# guard is checked separately: dropping any one of them prompts an install that
# cannot answer, and an install that cannot answer hangs.
for guard in '\[ -z "\$\{2:-\}" \]' \
             '\[ -z "\$\{DPKG_ROOT:-\}" \]' \
             '"\$\{DEBIAN_FRONTEND:-\}" != "noninteractive"' \
             '\[ -t 0 \]' \
             '\[ -t 1 \]'; do
  if hasre "$GATE_SRC" "$guard"; then
    ok "postinst prompts only when: $guard"
  else
    bad "postinst is missing the prompt guard $guard"
  fi
done
# The menu is offered only when the registry had something to offer, so a
# dormant package still asks nothing.
if hasre "$GATE_SRC" 'if \[ -n "\$\{tnd_offer\}" \]; then'; then
  ok "postinst asks nothing when the registry offers nothing"
else
  bad "postinst does not gate the menu on the offer"
fi
rm -f "$GATE_SRC"
if grep -qE '^[[:space:]]*read([[:space:]]|$)' "$D/postinst"; then
  bad "postinst reads stdin, which would hang an unattended install"
else
  ok "postinst reads no stdin"
fi

# --- the two keys the configurator owns, and the flags that carry them ---
C="$S/tnd-server.conf"
for key in TND_MODEL_REVISION TND_SAMPLING_PROFILE; do
  # Shipped commented: unset means the model default and no profile, which is
  # the behaviour of every release before these keys existed. tnd-configure
  # rewrites the commented line where it stands rather than appending a second.
  if hasre "$C" "^# $key=$"; then
    ok "the conffile ships $key commented out"
  else
    bad "the conffile does not ship a commented $key"
  fi
  if hasre "$C" "^$key="; then
    bad "the conffile ships $key set, which would make the box look configured"
  else
    ok "the conffile does not ship $key set"
  fi
done
for flag in '--model-revision \${TND_MODEL_REVISION}' '--sampling-profile \${TND_SAMPLING_PROFILE}'; do
  if hasre "$S/tnd-server.service.in" "$flag"; then
    ok "the unit passes $flag"
  else
    bad "the unit does not pass $flag"
  fi
done

# --- the sidecar unit ------------------------------------------------
U="$S/tnd-metrics-sidecar.service"
for directive in 'BindsTo=tnd-server.service' 'PartOf=tnd-server.service' \
                 'After=tnd-server.service' 'RefuseManualStart=yes' \
                 'User=tnd-metrics' 'Group=tnd-metrics' \
                 'EnvironmentFile=/etc/tnd/metrics-sidecar.env' \
                 'ExecStart=/usr/bin/tnd-metrics-sidecar' \
                 'Restart=on-failure' 'RestartPreventExitStatus=78' \
                 'NoNewPrivileges=yes' 'ProtectSystem=strict' \
                 'CapabilityBoundingSet=' 'AmbientCapabilities='; do
  if has "$U" "$directive"; then ok "unit has $directive"; else bad "unit lacks $directive"; fi
done
# Never independently enabled.
if grep -qE '^\[Install\]' "$U"; then
  bad "the sidecar unit has an [Install] section"
else
  ok "the sidecar unit has no [Install] section"
fi
# Hardening that would break nvidia-smi or the device nodes must be absent.
for forbidden in PrivateDevices DeviceAllow SystemCallFilter DynamicUser \
                 MemoryDenyWriteExecute ProtectProc; do
  if grep -qE "^$forbidden=" "$U"; then
    bad "unit sets $forbidden, which breaks GPU access"
  else
    ok "unit does not set $forbidden"
  fi
done

# --- the env conffile: exactly seven keys ---------------------------
E="$S/tnd-metrics-sidecar.env"
lines=$(grep -c '' "$E")
if [ "$lines" -eq 7 ]; then
  ok "env file has exactly 7 lines"
else
  bad "env file has $lines lines, expected 7"
fi
# The sidecar rejects unknown TND_METRICS_* names and exits 78, which
# RestartPreventExitStatus makes terminal — so a stray key is fatal.
for key in TND_METRICS_LISTEN_ADDRESS TND_METRICS_GPU_ENABLED \
           TND_METRICS_GPU_INTERVAL TND_METRICS_GPU_TIMEOUT \
           TND_METRICS_NVIDIA_SMI_PATH TND_METRICS_DEVICE_TOMBSTONE_TTL \
           TND_METRICS_LOG_LEVEL; do
  if hasre "$E" "^$key="; then ok "env sets $key"; else bad "env is missing $key"; fi
done
if hasre "$E" '^TND_METRICS_LISTEN_ADDRESS=127\.0\.0\.1:8080$'; then
  ok "env defaults to the loopback bind"
else
  bad "env does not default to 127.0.0.1:8080"
fi
if grep -qE '^\s*#' "$E"; then
  bad "env file has a comment line (only the seven keys are allowed)"
else
  ok "env file carries no comments"
fi

# --- the native unit ------------------------------------------------
N="$S/tnd-server.service.in"
for directive in 'Wants=tnd-metrics-sidecar.service' 'RuntimeDirectory=tnd' \
                 'RuntimeDirectoryMode=0751' 'SupplementaryGroups=tnd-metrics'; do
  if has "$N" "$directive"; then ok "native unit has $directive"; else bad "native unit lacks $directive"; fi
done
# Requires= would let a metrics failure stop inference.
if grep -qE '^Requires=tnd-metrics-sidecar' "$N"; then
  bad "native unit Requires= the sidecar (metrics failure would stop inference)"
else
  ok "native unit does not Requires= the sidecar"
fi
# After= the sidecar would invert the sidecar's own ordering.
if grep -qE '^After=.*tnd-metrics-sidecar' "$N"; then
  bad "native unit orders itself After= the sidecar (inverted)"
else
  ok "native unit does not order itself After= the sidecar"
fi
# The pre-existing knobs must be untouched.
for directive in 'Restart=on-failure' 'RestartSec=5' 'TimeoutStartSec=600' \
                 'KillSignal=SIGTERM' 'TimeoutStopSec=30'; do
  if has "$N" "$directive"; then ok "native unit still has $directive"; else bad "native unit lost $directive"; fi
done

# =========================================================================
# ARCHIVE TIER -- only with a .deb argument.
#
# Everything above reads debian/ and scripts/systemd/. That cannot see a file
# debian/rules installs but the build never produced, nor a control script that
# went into the archive from somewhere else -- which is exactly the error this
# tier exists to catch, since the CPack route has a same-named postinst that
# ships none of these binaries.
# =========================================================================
if [ -n "$DEB" ]; then
  [ -f "$DEB" ] || { echo "no such package: $DEB" >&2; exit 2; }
  command -v dpkg-deb >/dev/null 2>&1 || {
    echo "dpkg-deb is not installed, so the archive tier cannot run." >&2
    echo "Re-run with no arguments for the source tier alone." >&2
    exit 2
  }
  pkg=$(dpkg-deb -f "$DEB" Package 2>/dev/null)
  [ "$pkg" = "tensor-native-driver" ] || {
    echo "not the core package: $DEB is '${pkg:-unreadable}', expected tensor-native-driver" >&2
    exit 2
  }

  WORK=$(mktemp -d) || exit 2
  trap 'rm -rf "$WORK"' EXIT INT TERM
  payload="$WORK/payload"
  control="$WORK/control"

  echo
  echo "--- archive: $(basename "$DEB") ---"

  if dpkg-deb -x "$DEB" "$payload" 2>/dev/null && dpkg-deb -e "$DEB" "$control" 2>/dev/null; then
    ok "the archive unpacks"

    # 1. the configurator is on the box, can be run, and is THIS revision of it.
    # The byte compare is the only check here that catches a stale artifact: an
    # older tnd-configure already carries --print-hint and imports the resolver
    # fine, so it satisfies every behavioural check while shipping whatever bug
    # the source tree has since fixed. debian/rules copies the file verbatim,
    # so the bytes are expected to match exactly.
    CFG="$payload/usr/bin/tnd-configure"
    SRC_CFG="$REPO_ROOT/scripts/deb/tnd-configure"
    if [ -f "$CFG" ]; then
      ok "payload carries /usr/bin/tnd-configure"
      if [ -x "$CFG" ]; then
        ok "/usr/bin/tnd-configure is executable"
      else
        bad "/usr/bin/tnd-configure is not executable"
      fi
      if cmp -s "$CFG" "$SRC_CFG"; then
        ok "the packaged configurator is byte-identical to $SRC_CFG"
      else
        bad "the packaged configurator differs from $SRC_CFG (a stale artifact?)"
      fi
    else
      bad "payload has no /usr/bin/tnd-configure (debian/rules installs it; did the build run that rule?)"
    fi

    # 1b. the resolver installed beside the configurator is THIS revision of it.
    # The import probe below proves the module loads; it cannot tell a current
    # module from a stale one, and PROFILE_NAMES lives in this file. A stale copy
    # would therefore load the new registry and then refuse its workload names as
    # unknown. Same reasoning, same check as the configurator above.
    RES="$payload/usr/lib/python3/dist-packages/tnd/sampling_profiles.py"
    SRC_RES="$REPO_ROOT/python/tnd/sampling_profiles.py"
    if [ -f "$RES" ]; then
      if cmp -s "$RES" "$SRC_RES"; then
        ok "the packaged resolver is byte-identical to $SRC_RES"
      else
        bad "the packaged resolver differs from $SRC_RES (a stale artifact?)"
      fi
    else
      bad "payload has no /usr/lib/python3/dist-packages/tnd/sampling_profiles.py"
    fi

    # 2. the registry ships, parses, and is the same generation as the source
    REG="$payload/usr/lib/python3/dist-packages/tnd/sampling_profiles.yaml"
    SRC_REG="$REPO_ROOT/python/tnd/sampling_profiles.yaml"
    if [ -f "$REG" ]; then
      ok "payload carries the sampling-profile registry"
      # Byte-for-byte, for the same reason the configurator is compared that
      # way: the value checks below read a handful of scalars, so an archive
      # carrying an older registry with the same approved values but different
      # revisions, source_refs, limitations or display names passes every one of
      # them. Most of a candidate entry IS that metadata. The registry is
      # installed by copying python/tnd wholesale, so the bytes must match.
      if cmp -s "$REG" "$SRC_REG"; then
        ok "the packaged registry is byte-identical to $SRC_REG"
      else
        bad "the packaged registry differs from $SRC_REG (a stale artifact?)"
      fi
      if python3 -c 'import yaml' >/dev/null 2>&1; then
        # The approved values, by value. A registry that parses says nothing
        # about what a client is offered; these are the scalars the server will
        # serve when the operator picks the one workload on offer.
        #
        # The registry also ships hidden candidates, so the count that matters
        # is not the number of entries but the number of APPROVED profiles: one.
        # Every candidate is named here, so an entry nobody reviewed cannot
        # arrive unnoticed, and an approval added to any of them is caught by
        # the count rather than by inspection.
        if python3 - "$REG" <<'REGCHECK' >"$WORK/registry.log" 2>&1
import sys, yaml

APPROVED_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# The models whose exact revision was shown to load, decode and serve, so both of
# their workloads reach a menu. Every profile named here must be approved and
# every profile NOT named here must not be, which is the pair of directions that
# makes this discriminating rather than a subset check.
EXPOSED = {
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
}

# Every entry that ships with NO approved profile, by identity, architecture, and
# the exact scalars both of its workloads carry. Naming them here is what stops
# an entry nobody reviewed arriving unnoticed; the approved-profile list below is
# what stops one of them being promoted unnoticed.
CANDIDATES = {
    "Qwen/Qwen2.5-Coder-32B-Instruct": (
        "381fc969f78efac66bc87ff7ddeadb7e73c218a7",
        "Qwen2ForCausalLM",
        {"temperature": 0.7, "top_k": 20, "top_p": 0.8},
    ),
    "zai-org/GLM-5.2": (
        "b4734de4facf877f85769a911abafc5283eab3d9",
        "GlmMoeDsaForCausalLM",
        {"top_p": 0.95},
    ),
    "zai-org/GLM-5.2-FP8": (
        "ba978f7d347eaf65d22f1a86833408afdb953541",
        "GlmMoeDsaForCausalLM",
        {"top_p": 0.95},
    ),
    "deepseek-ai/DeepSeek-V3.1": (
        "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db",
        "DeepseekV3ForCausalLM",
        {"temperature": 0.6, "top_p": 0.95},
    ),
}

doc = yaml.safe_load(open(sys.argv[1]))
entries = doc.get("entries") if isinstance(doc, dict) else None
if not entries:
    raise SystemExit("the shipped registry carries no entries")

shipped = {}
for entry in entries:
    model_id = entry.get("model_id")
    if model_id in shipped:
        raise SystemExit(f"duplicate model_id {model_id!r}")
    shipped[model_id] = entry
expected = set(EXPOSED) | set(CANDIDATES)
if set(shipped) != expected:
    raise SystemExit(
        f"the shipped registry carries {sorted(shipped)}, expected {sorted(expected)}"
    )

# Exactly the exposed models' two workloads are approved, and nothing else.
approved = sorted(
    (e["model_id"], name)
    for e in entries
    for name, p in (e.get("profiles") or {}).items()
    if (p or {}).get("approval") == "approved_to_ship"
)
want = sorted((m, w) for m in EXPOSED for w in ("code", "general"))
if approved != want:
    raise SystemExit(f"approved profiles are {approved}, expected {want}")

# Nothing reaches a menu without recording which route approved it.
for model_id, revision in EXPOSED.items():
    exposed = shipped[model_id]
    if exposed.get("revision") != revision:
        raise SystemExit(f"{model_id}: unexpected revision {exposed.get('revision')!r}")
    for name in ("code", "general"):
        prof = (exposed.get("profiles") or {}).get(name)
        if not prof:
            raise SystemExit(f"{model_id}: carries no {name!r} profile")
        if prof.get("approval_basis") != "owner_approval":
            raise SystemExit(
                f"{model_id} {name}: approval_basis is {prof.get('approval_basis')!r}"
            )

entry = shipped[APPROVED_MODEL]
if entry.get("revision") != "a09a35458c702b33eeacc393d103063234e8bc28":
    raise SystemExit(f"unexpected revision {entry.get('revision')!r}")
code = (entry.get("profiles") or {}).get("code")
if not code:
    raise SystemExit("the entry carries no 'code' profile")
if code.get("values") != {"temperature": 0.2, "top_k": 20, "top_p": 0.8}:
    raise SystemExit(f"unexpected values {code.get('values')!r}")
if code.get("approval_basis") != "owner_approval":
    raise SystemExit(f"unexpected approval_basis {code.get('approval_basis')!r}")
if "repetition_penalty" in code["values"]:
    raise SystemExit("the profile forces repetition_penalty; the checkpoint's own must survive")

# The approved model's other workload. `code` is the owner's temperature and
# `general` is the checkpoint's own; that one scalar is the whole difference
# between the two menu answers on this model.
general = (entry.get("profiles") or {}).get("general")
if not general:
    raise SystemExit("the approved entry carries no 'general' profile")
if general.get("values") != {"temperature": 0.7, "top_k": 20, "top_p": 0.8}:
    raise SystemExit(f"unexpected general values {general.get('values')!r}")
if general.get("source") != "checkpoint_generation_config":
    raise SystemExit(f"unexpected general source {general.get('source')!r}")
if general["values"]["temperature"] == code["values"]["temperature"]:
    raise SystemExit("code and general serve the same temperature on this checkpoint")
if "repetition_penalty" in general["values"]:
    raise SystemExit("the general profile forces repetition_penalty; the checkpoint's own must survive")

# The other exposed model: both workloads are the checkpoint's own values, so
# they are identical here, and the file must say so rather than imply a
# difference it does not have.
coder = shipped["Qwen/Qwen2.5-Coder-7B-Instruct"]
coder_profiles = coder.get("profiles") or {}
if sorted(coder_profiles) != ["code", "general"]:
    raise SystemExit(f"Coder-7B profiles are {sorted(coder_profiles)}, expected code+general")
for name, prof in coder_profiles.items():
    if prof.get("values") != {"temperature": 0.7, "top_k": 20, "top_p": 0.8}:
        raise SystemExit(f"Coder-7B {name}: unexpected values {prof.get('values')!r}")
    if "repetition_penalty" in prof["values"]:
        raise SystemExit(f"Coder-7B {name}: forces repetition_penalty; the checkpoint's 1.1 must survive")
if not any("identical values" in t for t in (coder.get("limitations") or [])):
    raise SystemExit("Coder-7B does not state that its two workloads carry identical values")
if not any("not a measurement" in t for t in (coder.get("limitations") or [])):
    raise SystemExit("Coder-7B does not state that its approval is not a measurement")

# The candidates, by identity and by value, so the archive is shown to carry
# what the source tree does rather than merely carrying extra entries.
for model_id, (revision, architecture, values) in CANDIDATES.items():
    cand = shipped[model_id]
    if cand.get("revision") != revision:
        raise SystemExit(f"{model_id}: unexpected revision {cand.get('revision')!r}")
    if cand.get("architecture") != architecture:
        raise SystemExit(f"{model_id}: unexpected architecture {cand.get('architecture')!r}")
    profiles = cand.get("profiles") or {}
    if sorted(profiles) != ["code", "general"]:
        raise SystemExit(f"{model_id}: profiles are {sorted(profiles)}, expected code+general")
    for name, prof in profiles.items():
        if prof.get("values") != values:
            raise SystemExit(f"{model_id} {name}: unexpected values {prof.get('values')!r}")
        if prof.get("source") != "checkpoint_generation_config":
            raise SystemExit(f"{model_id} {name}: unexpected source {prof.get('source')!r}")
        if prof.get("approval") != "candidate":
            raise SystemExit(f"{model_id} {name}: is {prof.get('approval')!r}, expected candidate")
        if "approval_basis" in prof:
            raise SystemExit(f"{model_id} {name}: a candidate carries an approval_basis")
REGCHECK
        then
          ok "the shipped registry approves both workloads on the exposed models and hides the named candidates"
        else
          bad "the shipped registry is not the reviewed one: $(tail -1 "$WORK/registry.log")"
        fi
      else
        # A skip here would report a pass that measured nothing.
        bad "PyYAML is not installed, so the shipped registry could not be parsed"
      fi
    else
      bad "payload has no /usr/lib/python3/dist-packages/tnd/sampling_profiles.yaml"
    fi

    # 2b. the resolver the configurator imports actually resolves, from the
    # payload. The YAML above is a data file; this is the code beside it.
    #
    # Why not just run `tnd-configure --print-hint` here: that mode is total by
    # construction -- every failure is silence and exit 0 -- so it reports
    # success on a payload whose resolver has been deleted. The shipped registry
    # now has an entry, so a healthy payload does speak, but a broken one is
    # still silent and the silence still names no cause. The probe below is the
    # same import path with the exception-to-silence wrapper removed, so it
    # fails loudly and says why.
    #
    # SUPPORTED_ARCHITECTURES is accessed rather than just imported because a
    # tnd/models/ directory that lost its __init__.py still imports cleanly as
    # a PEP 420 namespace portion -- only touching the symbol notices.
    #
    # The stand-in mirrors _import_resolver: tnd/__init__.py pulls in the engine
    # and numpy, which a package payload is not required to be able to satisfy,
    # so the package is stood up as a namespace and never executed.
    if python3 - "$payload/usr/lib/python3/dist-packages" <<'PROBE' >"$WORK/probe.log" 2>&1
import importlib, importlib.util, sys, types

sys.path.insert(0, sys.argv[1])
spec = importlib.util.find_spec("tnd")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("the payload carries no importable tnd package")
stand_in = types.ModuleType("tnd")
stand_in.__path__ = list(spec.submodule_search_locations)
sys.modules["tnd"] = stand_in

sp = importlib.import_module("tnd.sampling_profiles")
models = importlib.import_module("tnd.models")
models.SUPPORTED_ARCHITECTURES
sp.selectable(sp.load_registry(sp.BUNDLED_REGISTRY))
PROBE
    then
      ok "the payload's resolver imports and reads its own registry"
    else
      bad "the payload's resolver does not import: $(tail -1 "$WORK/probe.log")"
    fi

    # 3. the dependency that makes the registry readable
    deps=$(dpkg-deb -f "$DEB" Depends 2>/dev/null)
    if echo "$deps" | grep -qE '(^|,)[[:space:]]*python3-yaml([[:space:]]*[,(]|[[:space:]]*$)'; then
      ok "the built package Depends on python3-yaml"
    else
      bad "the built package does not Depend on python3-yaml (got: $deps)"
    fi

    # 4. the configuration block is in the control script the archive actually
    # carries. THIS is the assertion that catches editing scripts/deb/postinst
    # -- the CPack control script -- instead of debian/postinst.
    PI="$control/postinst"
    if [ -f "$PI" ]; then
      # Every assertion below reads the CONFIGURATION BLOCK ALONE, not the whole
      # script. Grepping the file cannot witness these guards: postinst carries
      # an unrelated `[ -z "${DPKG_ROOT:-}" ]` in its systemd section, which
      # satisfied a file-wide grep even for a postinst with no gate at all.
      GATE="$WORK/postinst-gate"
      awk '
        /if \[ -x \/usr\/bin\/tnd-configure \]/ { inblk = 1 }
        inblk {
          print
          depth += gsub(/; then/, "; then")
          if ($0 ~ /^[[:space:]]*fi[[:space:]]*$/) { depth--; if (depth == 0) exit }
        }' "$PI" > "$GATE"
      if [ -s "$GATE" ]; then
        ok "the archive's postinst carries a tnd-configure block"
      else
        bad "the archive's postinst has no tnd-configure block at all"
      fi
      # The offer must be CAPTURED and gated on, not merely printed: a postinst
      # that calls --print-hint unconditionally advertises and never asks.
      if grep -qE 'tnd_offer=\$\(/usr/bin/tnd-configure --print-hint' "$GATE"; then
        ok "the archive's postinst asks tnd-configure what there is to offer"
      else
        bad "the archive's postinst does not capture the offer (an unconditional hint, or the wrong postinst?)"
      fi
      # Each conjunct separately: an archive carrying the menu call without one
      # of these prompts an install that cannot answer.
      for guard in '\[ -z "\$\{2:-\}" \]' '\[ -z "\$\{DPKG_ROOT:-\}" \]' \
                   'DEBIAN_FRONTEND:-.*!= "noninteractive"' '\[ -t 0 \]' '\[ -t 1 \]'; do
        if grep -qE "$guard" "$GATE"; then
          ok "the archive's postinst prompts only when: $guard"
        else
          bad "the archive's postinst is missing the guard $guard"
        fi
      done
      if grep -qE '/usr/bin/tnd-configure \|\| true' "$GATE"; then
        ok "a cancelled menu cannot fail the install"
      else
        bad "the archive's menu call is not guarded with || true"
      fi
    else
      bad "the archive carries no postinst"
    fi

    # 5. the conffile and the unit the operator configures through
    CONF="$payload/etc/tnd-server/tnd-server.conf"
    if [ -f "$CONF" ]; then
      ok "payload carries /etc/tnd-server/tnd-server.conf"
      for key in TND_MODEL_REVISION TND_SAMPLING_PROFILE; do
        if grep -qE "^# $key=$" "$CONF"; then
          ok "the shipped conffile offers $key commented out"
        else
          bad "the shipped conffile does not offer a commented $key"
        fi
      done
    else
      bad "payload has no /etc/tnd-server/tnd-server.conf"
    fi

    UNIT="$payload/lib/systemd/system/tnd-server.service"
    if [ -f "$UNIT" ]; then
      ok "payload carries the tnd-server unit"
      for flag in model-revision sampling-profile; do
        if grep -qE -- "--$flag " "$UNIT"; then
          ok "the shipped unit passes --$flag"
        else
          bad "the shipped unit does not pass --$flag"
        fi
      done
    else
      bad "payload has no /lib/systemd/system/tnd-server.service"
    fi
  else
    bad "dpkg-deb could not unpack $DEB"
  fi
fi

echo
if [ "$fails" -eq 0 ]; then
  echo "test_deb_dpkg_contract: ALL CHECKS PASSED"
  exit 0
fi
echo "test_deb_dpkg_contract: $fails CHECK(S) FAILED" >&2
exit 1
