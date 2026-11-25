"""Tests of scripts/sirius_distributed_config.py and launcher_env.sh. No GPU."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


class DistributedConfig(unittest.TestCase):
    def read(self, yaml=None, env=None):
        with tempfile.TemporaryDirectory() as tmp:
            if yaml is not None:
                Path(tmp, "sirius.yaml").write_text(yaml)
            return subprocess.run(
                [sys.executable, SCRIPTS / "sirius_distributed_config.py"],
                cwd=tmp,
                env={"HOME": tmp, **(env or {})},
                capture_output=True,
                text=True,
            )

    def test_exports(self):
        done = self.read(
            "sirius:\n  distributed:\n    cluster: a b\n    node: { gpus: [0, 1] }\n"
        )
        self.assertEqual(done.returncode, 0)
        self.assertEqual(
            done.stdout.splitlines(),
            [
                "export SIRIUS_CLUSTER=${SIRIUS_CLUSTER:-'a b'}",
                "export SIRIUS_NODE_GPUS=${SIRIUS_NODE_GPUS:-0,1}",
            ],
        )

    def test_group_with_no_keys(self):
        done = self.read(
            "sirius:\n  distributed:\n    cluster: x\n    gateway:\n      # port: 1\n"
            "    node: {}\n"
        )
        self.assertEqual(done.returncode, 0)
        self.assertEqual(
            done.stdout.splitlines(), ["export SIRIUS_CLUSTER=${SIRIUS_CLUSTER:-x}"]
        )

    def test_no_file(self):
        done = self.read()
        self.assertEqual((done.returncode, done.stdout), (0, ""))

    def test_errors_print_nothing(self):
        for yaml in (
            "sirius:\n  distributed:\n    cluster: x\n    bogus: 1\n",
            "sirius:\n  distributed:\n    cluster: { a: [{ b: 1 }] }\n",
            "sirius:\n  distributed: [1, 2]\n",
            "sirius:\n  distributed: false\n",
            "sirius:\n  distributed:\n    node: { gpus: {} }\n",
            "sirius:\n  distributed:\n    node: { gpus: [] }\n",
            "sirius:\n  distributed:\n    nodes: {}\n",
            "sirius: [\n",
        ):
            done = self.read(yaml)
            self.assertNotEqual(done.returncode, 0, yaml)
            self.assertEqual(done.stdout, "", yaml)

    def test_missing_explicit_file(self):
        fallback = "sirius:\n  distributed:\n    cluster: other\n"
        done = self.read(fallback, {"SIRIUS_CONFIG_FILE": "/nonexistent/sirius.yaml"})
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(done.stdout, "")


class LauncherEnv(unittest.TestCase):
    def source(self, rails, env):
        """Sources launcher_env.sh on a host whose rail NICs are `rails` ("" is none)."""
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(SCRIPTS / "launcher_env.sh", tmp)
            found = f"echo {rails}" if rails else "return 1"
            Path(tmp, "sirius_net.sh").write_text(
                f"sirius_rail_devices() {{ {found}; }}\n"
            )
            show = "$UCX_TLS $UCX_NET_DEVICES ${SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING:-unset}"
            return subprocess.run(
                [
                    "bash",
                    "-euc",
                    f'source "$1/launcher_env.sh" && echo "{show}"',
                    "-",
                    tmp,
                ],
                env={"PATH": "/usr/bin:/bin", **env},
                capture_output=True,
                text=True,
            )

    def test_rails_write_over_nixl(self):
        done = self.source("mlx5_0:1,mlx5_1:1", {"UCX_NET_DEVICES": "rails"})
        self.assertEqual(done.stdout, "all mlx5_0:1,mlx5_1:1 never\n", done.stderr)

    def test_rails_keep_a_set_host_staging(self):
        env = {
            "UCX_NET_DEVICES": "rails",
            "SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING": "auto",
        }
        done = self.source("mlx5_0:1,mlx5_1:1", env)
        self.assertEqual(done.stdout, "all mlx5_0:1,mlx5_1:1 auto\n", done.stderr)

    def test_tcp_leaves_host_staging_to_the_gateway(self):
        done = self.source("mlx5_0:1,mlx5_1:1", {"UCX_NET_DEVICES": "bond0"})
        self.assertEqual(
            done.stdout, "cuda_copy,cuda_ipc,tcp,self bond0 unset\n", done.stderr
        )

    def test_rails_without_rail_nics_fail(self):
        done = self.source("", {"UCX_NET_DEVICES": "rails"})
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(done.stdout, "")


if __name__ == "__main__":
    unittest.main()
