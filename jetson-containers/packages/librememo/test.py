#!/usr/bin/env python3
"""Smoke test executed by dusty-nv/jetson-containers after building the librememo package."""

import subprocess
import sys

print("Testing LibreMemo Jetson container installation...")
import huggingface_hub  # noqa: F401
import pyarrow  # noqa: F401
import requests  # noqa: F401
import librememo  # noqa: F401

subprocess.run(["librememo-contribute", "--help"], check=True, stdout=subprocess.DEVNULL)
subprocess.run(["librememo-contribute", "enrich", "--help"], check=True, stdout=subprocess.DEVNULL)
subprocess.run(["librememo-enrich", "--help"], check=True, stdout=subprocess.DEVNULL)
subprocess.run(["librememo-detect-hw", "--mode", "both", "--mock-gpu", "Jetson Orin 64GB,65536,8.7,64"], check=True)
print(f"LibreMemo {librememo.__version__} Jetson container OK!", file=sys.stdout)
