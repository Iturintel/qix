"""The qix Helm chart (deploy/helm/qix) and the plain manifest (deploy/k8s/qix.yaml) say the same thing.

The plain manifest is written by hand for people who do not use Helm. These tests keep it equal to what the
chart renders with its defaults, and check the properties a GPU server needs on Kubernetes.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy" / "helm" / "qix"
PLAIN = ROOT / "deploy" / "k8s" / "qix.yaml"
MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Labels and annotations only Helm adds; the plain manifest has no release to name.
HELM_ONLY_LABELS = ("helm.sh/chart", "app.kubernetes.io/version", "app.kubernetes.io/managed-by")


def _docs(text: str) -> dict[str, dict]:
    return {d["kind"]: d for d in yaml.safe_load_all(text) if d}


def _strip_helm(obj: dict) -> dict:
    for meta in (obj.get("metadata", {}), obj.get("spec", {}).get("template", {}).get("metadata", {})):
        labels = meta.get("labels", {})
        for k in HELM_ONLY_LABELS:
            labels.pop(k, None)
        ann = meta.get("annotations", {})
        for k in ("checksum/env", "helm.sh/resource-policy"):
            ann.pop(k, None)
        if "annotations" in meta and not ann:
            del meta["annotations"]
    return obj


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_plain_manifest_equals_the_chart_rendered_with_its_defaults():
    out = subprocess.run(
        ["helm", "template", "qix", str(CHART), "--set", f"model={MODEL}"],
        check=True, capture_output=True, text=True,
    ).stdout
    rendered = {k: _strip_helm(v) for k, v in _docs(out).items() if k != "Pod"}  # Pod = the `helm test` hook
    plain = _docs(PLAIN.read_text())
    assert sorted(rendered) == sorted(plain) == ["ConfigMap", "Deployment", "PersistentVolumeClaim", "Service"]
    for kind in plain:
        assert rendered[kind] == plain[kind], kind


def test_the_server_gets_gpus_shm_a_long_start_and_no_rolling_update():
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    plain = _docs(PLAIN.read_text())
    dep = plain["Deployment"]
    pod = dep["spec"]["template"]["spec"]
    (c,) = pod["containers"]

    # Recreate: a rolling update would wait for the GPUs the old pod still holds.
    assert dep["spec"]["strategy"] == {"type": "Recreate"}
    assert c["resources"]["limits"]["nvidia.com/gpu"] == values["gpus"] == 1
    assert c["image"].startswith(values["image"]["repository"] + ":")

    shm = next(v for v in pod["volumes"] if v["name"] == "shm")
    assert shm["emptyDir"]["medium"] == "Memory"
    assert {"name": "shm", "mountPath": "/dev/shm"} in c["volumeMounts"]

    # The port opens only after the model loads: the startup probe must allow 20 minutes.
    sp = c["startupProbe"]
    assert sp["httpGet"]["path"] == "/health"
    assert sp["periodSeconds"] * sp["failureThreshold"] >= 20 * 60
    assert "tcpSocket" in c["livenessProbe"], "a sleeping rank answers 503 on /health and must not be restarted"

    # The shared settings contract, with the container paths the image expects.
    env = plain["ConfigMap"]["data"]
    assert env["QIX_CACHE_DIR"] == "/cache/qix" and env["HF_HOME"] == "/cache/huggingface"
    assert env["QIX_PORT"] == str(values["port"]) == str(c["ports"][0]["containerPort"])
    assert env["QIX_HOST"] == "0.0.0.0" and env["QIX_MODEL"]

    # No authentication in the open edition, so the Service stays inside the cluster.
    assert plain["Service"]["spec"]["type"] == values["service"]["type"] == "ClusterIP"


def _render(*sets: str) -> subprocess.CompletedProcess:
    cmd = ["helm", "template", "qix", str(CHART), "--set", f"model={MODEL}"]
    for s in sets:
        cmd += ["--set", s]
    return subprocess.run(cmd, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_numeric_args_render_as_strings():
    # `--set args={--max-num-seqs,64}` makes 64 an int; Kubernetes rejects a non-string arg.
    out = _render("args={--max-num-seqs,64}")
    assert out.returncode == 0, out.stderr
    (c,) = _docs(out.stdout)["Deployment"]["spec"]["template"]["spec"]["containers"]
    assert c["args"] == ["--max-num-seqs", "64"]
    assert all(isinstance(a, str) for a in c["args"])


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_replicas_check_applies_only_to_the_charts_own_claim():
    refused = _render("replicaCount=2")
    assert refused.returncode != 0 and "ReadWriteMany" in refused.stderr
    assert _render("replicaCount=2", "cache.persistence.accessModes={ReadWriteMany}").returncode == 0
    # The user's own claim: the chart makes no PVC, so accessModes says nothing about it.
    own = _render("replicaCount=2", "cache.persistence.existingClaim=shared-rwx")
    assert own.returncode == 0, own.stderr
    assert "PersistentVolumeClaim" not in _docs(own.stdout)


def test_no_service_link_variables_share_the_qix_prefix():
    # A Service named qix makes Kubernetes inject QIX_PORT=tcp://... and QIX_SERVICE_HOST into the pod.
    pod = _docs(PLAIN.read_text())["Deployment"]["spec"]["template"]["spec"]
    assert pod["enableServiceLinks"] is False


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_the_helm_test_pod_is_not_selected_by_the_service():
    out = _render()
    assert out.returncode == 0, out.stderr
    docs = _docs(out.stdout)
    selector = docs["Service"]["spec"]["selector"]
    labels = docs["Pod"]["metadata"]["labels"]
    assert selector and not selector.items() <= labels.items()
    assert not set(selector) & set(labels)
    assert docs["Deployment"]["spec"]["template"]["spec"]["enableServiceLinks"] is False


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
@pytest.mark.parametrize("cluster, sets, runtime_class, warns", [
    # k3s with no device plugin yet: the RuntimeClass "nvidia" exists, no node offers a GPU.
    ({"rc": {"metadata": {"name": "nvidia"}}, "gpus": None}, [], "nvidia", True),
    ({"rc": {}, "gpus": "1"}, [], None, False),                         # a ready GPU node, no RuntimeClass
    ({"rc": {}, "gpus": "1"}, ["gpus=2"], None, True),                  # too few GPUs on any node
    ({"rc": {"metadata": {"name": "nvidia"}}, "gpus": None}, ["runtimeClassName="], None, True),
    ({"rc": {"metadata": {"name": "nvidia"}}, "gpus": None}, ["clusterChecks=false"], None, False),
    # k3s makes the RuntimeClass even with no NVIDIA runtime: a pod that asks for no GPU does not take it.
    ({"rc": {"metadata": {"name": "nvidia"}}, "gpus": None}, ["gpus=0"], None, False),
    ({"rc": {}, "gpus": "1k"}, [], None, False),                        # a quantity atoi cannot read: no warning
])
def test_cluster_checks_pick_the_runtime_class_and_warn_without_a_gpu_node(tmp_path, cluster, sets,
                                                                           runtime_class, warns):
    # `lookup` reads a live cluster, which a test has none of: render a copy of the chart whose two lookups read
    # values instead, with NOTES.txt wrapped in a ConfigMap so `helm template` renders it too.
    chart = tmp_path / "qix"
    shutil.copytree(CHART, chart)
    helpers = chart / "templates" / "_helpers.tpl"
    text = helpers.read_text()
    for call, value in (('lookup "node.k8s.io/v1" "RuntimeClass" "" "nvidia"', ".Values.testRuntimeClass"),
                        ('lookup "v1" "Node" "" ""', ".Values.testNodes")):
        assert call in text
        text = text.replace(call, value)
    helpers.write_text(text)
    notes = (chart / "templates" / "NOTES.txt").read_text()
    (chart / "templates" / "notes.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata: {name: notes}\ndata:\n  notes: |\n"
        + "".join(f"    {line}\n" for line in notes.split("\n")))
    alloc = {"cpu": "8"} if cluster["gpus"] is None else {"nvidia.com/gpu": cluster["gpus"]}
    values = tmp_path / "cluster.yaml"
    values.write_text(yaml.safe_dump({"testRuntimeClass": cluster["rc"],
                                      "testNodes": {"items": [{"status": {"allocatable": alloc}}]}}))
    cmd = ["helm", "template", "qix", str(chart), "--set", f"model={MODEL}", "-f", str(values)]
    for s in sets:
        cmd += ["--set", s]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    docs = _docs(out.stdout)
    pod = docs["Deployment"]["spec"]["template"]["spec"]
    assert pod.get("runtimeClassName") == runtime_class
    notes_out = next(d for d in yaml.safe_load_all(out.stdout) if d and d["metadata"]["name"] == "notes")["data"]["notes"]
    assert ("so the pod will stay Pending" in notes_out) is warns
    if warns:
        assert "nvidia.com/gpu.present=true" in notes_out and "nvdp/nvidia-device-plugin" in notes_out
