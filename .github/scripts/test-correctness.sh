#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

wheel_test_dir=$(mktemp -d)
"$PYTHON" -m pip install --no-deps --target "${wheel_test_dir}" "${WHEEL_OUTPUT}"/*.whl
cp -r test "${wheel_test_dir}/test"
mkdir -p "${wheel_test_dir}/scripts/ci"
cp scripts/ci/optest_to_junit.py "${wheel_test_dir}/scripts/ci/"
cp pyproject.toml "${wheel_test_dir}/pyproject.toml"
(
  cd "${wheel_test_dir}"
  "$PYTHON" -m pytest test -s --tb=short -m "not slow" \
    --junitxml="${WHEEL_OUTPUT}/boltops_test.xml"
)
