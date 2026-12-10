"""The launcher that lets other devices on the same network open the app.

Only its choice of address is tested here. Starting a server that listens on every
network interface is checked by hand.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "serve.py"


def launcher() -> ModuleType:
    spec = importlib.util.spec_from_file_location("serve_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_address_only_this_computer_can_use_is_left_out():
    found = ["127.0.0.1", "169.254.12.7", "192.168.1.20"]

    assert launcher().usable(found) == ["192.168.1.20"]


def test_one_address_becomes_the_address_of_the_join_link():
    chosen = launcher().join_address(["192.168.1.20"], 8000, configured="")

    assert chosen == "http://192.168.1.20:8000"


def test_a_localhost_setting_is_replaced_because_a_phone_cannot_open_it():
    serve = launcher()

    for configured in ("http://localhost:8000", "http://127.0.0.1:8000/"):
        assert serve.join_address(["192.168.1.20"], 8011, configured=configured) == (
            "http://192.168.1.20:8011"
        )


def test_an_address_that_was_set_on_purpose_is_kept():
    chosen = launcher().join_address(["192.168.1.20"], 8000, configured="https://demo.example.org")

    assert chosen is None


def test_with_several_addresses_none_is_chosen():
    chosen = launcher().join_address(["192.168.1.20", "10.0.0.5"], 8000, configured="")

    assert chosen is None


def test_with_no_address_none_is_chosen():
    assert launcher().join_address([], 8000, configured="") is None
