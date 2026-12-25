#!/usr/bin/env python3
"""Prints the distributed: section of sirius.yaml as shell defaults, for the launch scripts to eval.

Looks for the file where Sirius does: $SIRIUS_CONFIG_FILE, ./sirius.yaml, ~/.sirius/sirius.yaml.
Each line is `export VAR=${VAR:-value}`, so a variable the user exported wins over the file. The
value is shell-quoted, so it cannot run code when eval'd. On any error it prints nothing to stdout
and exits non-zero: the scripts stop instead of running with half the file applied.
"""

import os
import shlex
import sys
from pathlib import Path

# Key path in sirius.distributed -> the variable the scripts read.
KEYS = {
    ("cluster",): "SIRIUS_CLUSTER",
    ("gateway", "port"): "SIRIUS_GATEWAY_PORT",
    ("gateway", "host"): "SIRIUS_GATEWAY_HOST",
    ("gateway", "networks"): "SIRIUS_GATEWAY_PRIORITY_NETWORKS",
    ("gateway", "min_workers"): "SIRIUS_GATEWAY_MIN_WORKERS",
    ("gateway", "join_wait"): "SIRIUS_GATEWAY_JOIN_WAIT",
    ("gateway", "statement_timeout"): "SIRIUS_GATEWAY_STATEMENT_TIMEOUT",
    ("node", "gpus"): "SIRIUS_NODE_GPUS",
    ("node", "cpus"): "SIRIUS_NODE_CPUS",
    ("node", "networks"): "SIRIUS_NODE_NETWORKS",
    ("node", "quack_port"): "SIRIUS_NODE_QUACK_PORT",
    ("node", "exchange_port"): "SIRIUS_NODE_EXCHANGE_PORT",
    ("exchange", "host_staging"): "SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING",
    ("exchange", "tcp_lanes"): "SIRIUS_GATEWAY_EXCHANGE_TCP_LANES",
    ("exchange", "mnnvl"): "SIRIUS_GATEWAY_EXCHANGE_MNNVL",
    ("exchange", "frame_bytes"): "SIRIUS_GATEWAY_EXCHANGE_FRAME_BYTES",
    ("exchange", "send_frames"): "SIRIUS_GATEWAY_EXCHANGE_SEND_FRAMES",
    (
        "exchange",
        "recv_frames_per_peer",
    ): "SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER",
    ("exchange", "max_queued_bytes"): "SIRIUS_GATEWAY_EXCHANGE_MAX_QUEUED_BYTES",
    ("ucx", "tls"): "UCX_TLS",
    ("ucx", "net_devices"): "UCX_NET_DEVICES",
    ("ucx", "rails"): "SIRIUS_UCX_RAILS",
}
# A group may be there with every key commented out; YAML then gives it no value.
GROUPS = {keys[:-1] for keys in KEYS}


def config_path():
    # Sirius takes a set SIRIUS_CONFIG_FILE as the only candidate, and fails if it is missing.
    explicit = os.environ.get("SIRIUS_CONFIG_FILE")
    if explicit is not None:
        if not Path(explicit).is_file():
            sys.exit(f"SIRIUS_CONFIG_FILE points to non-existent file: {explicit}")
        return Path(explicit)
    for candidate in ("sirius.yaml", "~/.sirius/sirius.yaml"):
        if Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser()
    return None


def flatten(node, prefix=()):
    for key, value in node.items():
        path = prefix + (key,)
        if path in GROUPS and value is None:
            continue
        # Only a known group is opened: an empty mapping anywhere else is a wrong value.
        if path in GROUPS and isinstance(value, dict):
            yield from flatten(value, path)
        else:
            yield path, value


def scalar(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    return None


def shell_value(value):
    if isinstance(value, list):  # gpus: [0, 1]
        items = [scalar(v) for v in value]
        return None if None in items or not items else ",".join(items)
    return scalar(value)


def main():
    path = config_path()
    if path is None:
        return 0
    try:
        import yaml
    except ImportError:
        sys.exit(f"reading {path} needs PyYAML: run the script through pixi run")
    try:
        doc = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        sys.exit(f"{path}: {error}")
    sirius = doc.get("sirius") if isinstance(doc, dict) else None
    section = sirius.get("distributed") if isinstance(sirius, dict) else None
    if section is None:
        return 0
    if not isinstance(section, dict):
        sys.exit(f"{path}: sirius.distributed must be a mapping")
    # Check every key before printing any line.
    lines = []
    for keys, value in flatten(section):
        name = "sirius.distributed." + ".".join(str(k) for k in keys)
        var = KEYS.get(keys)
        if var is None:
            known = ", ".join(".".join(k) for k in KEYS)
            sys.exit(f"{path}: unknown key {name} (known: {known})")
        # YAML 1.1 reads a bare off as False.
        if keys == ("exchange", "mnnvl") and value is False:
            value = "off"
        text = shell_value(value)
        if text is None:
            sys.exit(f"{path}: {name} must be a string, a number or a list of them")
        lines.append(f"export {var}=${{{var}:-{shlex.quote(text)}}}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
