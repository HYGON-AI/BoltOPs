# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Tests for install-hcu-dsl.py."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "install-hcu-dsl.py"
SPEC = importlib.util.spec_from_file_location("install_hcu_dsl", SCRIPT_PATH)
INSTALLER = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = INSTALLER
SPEC.loader.exec_module(INSTALLER)


class InstallHcuDslTests(unittest.TestCase):
    def test_parse_index_versions_pip_text_output(self):
        sample = (
            "WARNING: pip is being invoked...\n"
            "tilelang (0.1.8+dtk2604.torch2110.261101)\n"
            "Available versions: 0.1.8+dtk2604.torch2120.261201, "
            "0.1.8+dtk2604.torch2110.261101, 0.1.7\n"
        )
        self.assertEqual(
            INSTALLER.parse_index_versions(sample),
            [
                "0.1.8+dtk2604.torch2120.261201",
                "0.1.8+dtk2604.torch2110.261101",
                "0.1.7",
            ],
        )

    def test_parse_index_versions_empty_or_missing(self):
        self.assertEqual(INSTALLER.parse_index_versions("No matching distribution"), [])
        self.assertEqual(INSTALLER.parse_index_versions("Available versions: "), [])

    def test_filter_hcu_versions_matches_dtk_and_torch(self):
        versions = [
            "3.9.0+dtk2604.torch2120.261103.gae0ddb",
            "3.8.0+dtk2610.torch2110.261103.gae0ddb",
            "3.6.0+dtk2604.torch2110.261201.g66e2a1",
            "3.6.0",
        ]
        self.assertEqual(
            INSTALLER.filter_hcu_versions(versions, "2604", "2.11.0"),
            ["3.6.0+dtk2604.torch2110.261201.g66e2a1"],
        )

    def test_install_package_falls_back_on_resolution_impossible(self):
        index_output = (
            "Available versions: "
            "0.1.9+dtk2604.torch2110.261202, "
            "0.1.8+dtk2604.torch2110.261201\n"
        )
        first_fail = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="ERROR: ResolutionImpossible: conflict\n",
        )
        second_ok = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="Successfully installed tilelang-0.1.8\n",
        )
        with (
            mock.patch.object(subprocess, "check_output", return_value=index_output) as mock_idx,
            mock.patch.object(subprocess, "run", side_effect=[first_fail, second_ok]) as mock_run,
        ):
            INSTALLER.install_package(
                package="tilelang",
                dtk_ver="2604",
                torch_version="2.11.0",
                index_url="http://pypi.local/simple/",
                constraint="/tmp/constraints.txt",
                extra_index_urls=["https://mirrors.aliyun.com/pypi/simple/"],
                trusted_hosts=["mirrors.aliyun.com"],
            )
            self.assertNotIn("--json", mock_idx.call_args[0][0])
            self.assertEqual(mock_run.call_count, 2)
            self.assertIn(
                "tilelang==0.1.8+dtk2604.torch2110.261201",
                mock_run.call_args_list[1][0][0],
            )

    def test_install_package_raises_on_non_resolution_error(self):
        index_output = "Available versions: 3.6.0+dtk2604.torch2110.261201\n"
        network_fail = subprocess.CompletedProcess(
            args=[],
            returncode=2,
            stdout="ERROR: ReadTimeoutError\n",
        )
        with (
            mock.patch.object(subprocess, "check_output", return_value=index_output),
            mock.patch.object(subprocess, "run", return_value=network_fail),
        ):
            with self.assertRaises(SystemExit) as ctx:
                INSTALLER.install_package(
                    package="triton",
                    dtk_ver="2604",
                    torch_version="2.11.0",
                    index_url="http://pypi.local/simple/",
                    constraint="/tmp/constraints.txt",
                )
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
