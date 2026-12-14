"""Black-box acceptance & regression tests for local /dev/ttyUSB0 ESP32 USB mode,
shared per-port serial locking, and concurrent AWS ECS production serving.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import hardware_in_the_loop.esp32_bridge as esp32_bridge
import visualization_3d.app as app_module
from visualization_3d.app import app


class _FakeSerialException(OSError):
    """Stand-in for serial.SerialException when mocking pyserial."""


class _FakeSerialPort:
    """In-memory fake pyserial.Serial port supporting deterministic responses & line noise."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout: float = 2.5,
        dsrdtr: bool = False,
        rtscts: bool = False,
        *,
        responses: dict[str, list[bytes]] | None = None,
        on_io=None,
        raise_on_write: Exception | None = None,
        raise_on_read: Exception | None = None,
        **kwargs,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.dsrdtr = dsrdtr
        self.rtscts = rtscts
        self.kwargs = kwargs
        self.dtr = True
        self.rts = True
        self.is_open = True
        self.in_waiting = 0
        self.writes: list[bytes] = []
        self._rx_queue: list[bytes] = []
        self._responses = responses or {}
        self._on_io = on_io
        self._raise_on_write = raise_on_write
        self._raise_on_read = raise_on_read
        self.reset_input_calls = 0

    def reset_input_buffer(self):
        self.reset_input_calls += 1

    def flush(self):
        pass

    def write(self, data: bytes):
        if self._on_io:
            self._on_io("write")
        if self._raise_on_write is not None:
            raise self._raise_on_write
        self.writes.append(data)
        cmd_line = data.decode("utf-8", errors="ignore").strip()
        cmd_key = cmd_line.split()[0] if cmd_line else ""
        if cmd_line in self._responses:
            self._rx_queue.extend(self._responses[cmd_line])
        elif cmd_key in self._responses:
            self._rx_queue.extend(self._responses[cmd_key])
        elif cmd_line.startswith("STATUS?"):
            self._rx_queue.append(
                b'{"role":"GATEWAY","mac":"AA:BB:CC:DD:EE:01","sta_ip":"192.168.1.50"}\n'
            )

    def readline(self) -> bytes:
        if self._on_io:
            self._on_io("read")
        if self._raise_on_read is not None:
            raise self._raise_on_read
        if self._rx_queue:
            return self._rx_queue.pop(0)
        return b""

    def close(self):
        self.is_open = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _reset_serial_state():
    """Clear any cached USB serial client / hardware agent pool handles between tests."""
    if hasattr(esp32_bridge, "close_shared_serial"):
        try:
            esp32_bridge.close_shared_serial("/dev/ttyUSB0")
        except Exception:
            pass
    if hasattr(app_module, "ESP32USBSerialClient"):
        cls = app_module.ESP32USBSerialClient
        for attr in ("_instances", "_clients", "_pool"):
            pool = getattr(cls, attr, None)
            if isinstance(pool, dict):
                for inst in list(pool.values()):
                    try:
                        inst.close()
                    except Exception:
                        pass
                pool.clear()
    with esp32_bridge.ESP32HardwareAgent._pool_lock:
        for ag in list(esp32_bridge.ESP32HardwareAgent._pool.values()):
            try:
                ag.close()
            except Exception:
                pass
        esp32_bridge.ESP32HardwareAgent._pool.clear()


@pytest.fixture(autouse=True)
def clean_serial_singletons():
    _reset_serial_state()
    yield
    _reset_serial_state()


def _install_fake_serial(monkeypatch, factory):
    fake_mod = SimpleNamespace(
        Serial=factory,
        SerialException=_FakeSerialException,
    )
    monkeypatch.setitem(sys.modules, "serial", fake_mod)
    monkeypatch.setattr(esp32_bridge, "serial", fake_mod, raising=False)
    return fake_mod


def test_edge_and_edge_console_routes_return_200():
    client = TestClient(app)
    for route in ("/edge", "/edge-console"):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"
        body = resp.text
        assert "chartOrbit" in body
        assert "btnUsb" in body
        assert "btnSrv" in body


def test_usb_status_local_present_missing_and_production(monkeypatch):
    client = TestClient(app)
    opened_ports: list[str] = []

    def fail_if_opened(*args, **kwargs):
        opened_ports.append(str(args[0] if args else kwargs.get("port")))
        raise AssertionError("GET /api/esp32/usb/status must never open the serial port")

    _install_fake_serial(monkeypatch, fail_if_opened)

    # 1. Local mode, /dev/ttyUSB0 present
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(os.path, "exists", lambda p: p == "/dev/ttyUSB0")
    r_present = client.get("/api/esp32/usb/status")
    assert r_present.status_code == 200
    d_present = r_present.json()
    assert d_present["available"] is True
    assert d_present["port"] == "/dev/ttyUSB0"
    assert d_present["pyserial_installed"] is True
    assert d_present["environment"] == "local"
    assert d_present["mode"] == "backend_serial"

    # 2. Local mode, /dev/ttyUSB0 missing
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    r_missing = client.get("/api/esp32/usb/status")
    assert r_missing.status_code == 200
    d_missing = r_missing.json()
    assert d_missing["available"] is False
    assert d_missing["environment"] == "local"
    assert d_missing["mode"] == "web_serial_only"

    # 3. Production mode (AWS ECS), even if device path check returns True
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(os.path, "exists", lambda p: True)
    r_prod = client.get("/api/esp32/usb/status")
    assert r_prod.status_code == 200
    d_prod = r_prod.json()
    assert d_prod["available"] is False
    assert d_prod["environment"] == "production"
    assert d_prod["mode"] == "web_serial_only"
    assert opened_ports == []


def test_usb_serial_commands_boot_banner_skip_non_reset_open_and_handle_reuse(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(os.path, "exists", lambda p: p == "/dev/ttyUSB0")

    opened: list[_FakeSerialPort] = []
    responses = {
        "RESET": [
            b"ets Jul 29 2019 12:21:46\n",
            b"[NanoDynamics] OTA TinyML PINN HTTP Server listening on port 80\n",
            b'{"step":0,"t_s":0.0,"x_km":6778.137,"y_km":0.0,"z_km":0.0,"alt_km":400.0}\n',
        ],
        "STEP": [
            b"\n",
            b"DEBUG: running tinyml int8 kernel...\n",
            b'{"step":1,"t_s":60.0,"x_km":6771.2,"y_km":459.8,"z_km":0.0,"alt_km":399.9,"t_infer_ms":1.72}\n',
        ],
        "BLINK": [
            b'{"blinked":true,"count":3,"mac":"AC:67:B2:37:FF:58"}\n',
        ],
    }

    def factory(port, baudrate=115200, timeout=2.5, dsrdtr=False, rtscts=False, **kwargs):
        ser = _FakeSerialPort(
            port,
            baudrate=baudrate,
            timeout=timeout,
            dsrdtr=dsrdtr,
            rtscts=rtscts,
            responses=responses,
            **kwargs,
        )
        opened.append(ser)
        return ser

    _install_fake_serial(monkeypatch, factory)
    client = TestClient(app)

    r_reset = client.post("/api/esp32/usb/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["step"] == 0

    r_step = client.post("/api/esp32/usb/step?dt=60.0")
    assert r_step.status_code == 200
    step_json = r_step.json()
    assert step_json["step"] == 1
    assert step_json["t_s"] == pytest.approx(60.0)

    r_blink = client.post("/api/esp32/usb/blink")
    assert r_blink.status_code == 200
    assert r_blink.json()["blinked"] is True

    # Persistent handle reuse: opened once across RESET -> STEP -> BLINK
    assert len(opened) == 1
    ser = opened[0]
    assert ser.dsrdtr is False
    assert ser.rtscts is False
    assert ser.dtr is False
    assert ser.rts is False
    assert ser.writes == [b"RESET\n", b"STEP 60.0\n", b"BLINK\n"]


@pytest.mark.parametrize("bad_dt", [0.0, -10.0, 300.1, 999.0])
def test_usb_step_rejects_invalid_dt_with_422(bad_dt):
    client = TestClient(app)
    resp = client.post(f"/api/esp32/usb/step?dt={bad_dt}")
    assert resp.status_code == 422


def test_usb_errors_missing_port_production_and_missing_pyserial(monkeypatch):
    client = TestClient(app)

    # Missing port -> 503
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    for ep in ("/api/esp32/usb/step?dt=10.0", "/api/esp32/usb/blink", "/api/esp32/usb/reset"):
        r = client.post(ep)
        assert r.status_code == 503

    # Production environment -> 503 even if path exists
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(os.path, "exists", lambda p: True)
    for ep in ("/api/esp32/usb/step?dt=10.0", "/api/esp32/usb/blink", "/api/esp32/usb/reset"):
        r = client.post(ep)
        assert r.status_code == 503

    # Missing pyserial -> 503
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(os.path, "exists", lambda p: True)
    real_import = __import__

    def block_serial(name, *args, **kwargs):
        if name == "serial":
            raise ImportError("No module named 'serial'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "serial", raising=False)
    monkeypatch.setattr("builtins.__import__", block_serial)
    r_no_pyserial = client.post("/api/esp32/usb/step?dt=10.0")
    assert r_no_pyserial.status_code == 503


def test_usb_timeout_malformed_json_and_reconnect_recovery(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(os.path, "exists", lambda p: p == "/dev/ttyUSB0")

    mode = {"behavior": "malformed"}
    opened: list[_FakeSerialPort] = []

    def factory(port, baudrate=115200, timeout=2.5, dsrdtr=False, rtscts=False, **kwargs):
        b = mode["behavior"]
        if b == "malformed":
            ser = _FakeSerialPort(
                port,
                baudrate=baudrate,
                timeout=timeout,
                dsrdtr=dsrdtr,
                rtscts=rtscts,
                responses={"STEP": [b"{broken_json\n"]},
            )
        elif b == "timeout":
            ser = _FakeSerialPort(
                port,
                baudrate=baudrate,
                timeout=0.05,
                dsrdtr=dsrdtr,
                rtscts=rtscts,
                responses={"STEP": [b"boot log only\n"]},
            )
        elif b == "serial_exc":
            ser = _FakeSerialPort(
                port,
                baudrate=baudrate,
                timeout=timeout,
                dsrdtr=dsrdtr,
                rtscts=rtscts,
                raise_on_write=_FakeSerialException("USB device disconnected"),
            )
        else:
            ser = _FakeSerialPort(
                port,
                baudrate=baudrate,
                timeout=timeout,
                dsrdtr=dsrdtr,
                rtscts=rtscts,
                responses={"STEP": [b'{"step":2,"t_s":120.0,"recovered":true}\n']},
            )
        opened.append(ser)
        return ser

    _install_fake_serial(monkeypatch, factory)
    client = TestClient(app)

    # 1. Malformed JSON -> 502
    r_mal = client.post("/api/esp32/usb/step?dt=10.0")
    assert r_mal.status_code == 502

    # 2. Timeout -> 502 (force short deadline via new instance)
    _reset_serial_state()
    mode["behavior"] = "timeout"
    # Patch perf_counter to advance quickly if timeout is 2.5s
    t_val = {"now": 0.0}
    real_perf = time.perf_counter

    def fast_clock():
        t_val["now"] += 0.8
        return real_perf() + t_val["now"]

    monkeypatch.setattr(time, "perf_counter", fast_clock)
    r_to = client.post("/api/esp32/usb/step?dt=10.0")
    assert r_to.status_code == 502
    monkeypatch.setattr(time, "perf_counter", real_perf)

    # 3. SerialException closes & clears handle -> 502, then next request reconnects -> 200
    _reset_serial_state()
    mode["behavior"] = "serial_exc"
    r_exc = client.post("/api/esp32/usb/step?dt=10.0")
    assert r_exc.status_code == 502

    mode["behavior"] = "ok"
    r_rec = client.post("/api/esp32/usb/step?dt=10.0")
    assert r_rec.status_code == 200
    assert r_rec.json()["recovered"] is True


def test_shared_per_port_lock_prevents_concurrent_contention(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(os.path, "exists", lambda p: p == "/dev/ttyUSB0")

    assert hasattr(esp32_bridge, "get_port_lock"), "esp32_bridge.get_port_lock(port) contract required"
    lock_a = esp32_bridge.get_port_lock("/dev/ttyUSB0")
    lock_b = esp32_bridge.get_port_lock("/dev/ttyUSB0")
    assert lock_a is lock_b

    io_guard = threading.Lock()
    active_io = {"count": 0, "max_concurrent": 0}

    def on_io(_op: str):
        with io_guard:
            active_io["count"] += 1
            if active_io["count"] > active_io["max_concurrent"]:
                active_io["max_concurrent"] = active_io["count"]
        time.sleep(0.015)
        with io_guard:
            active_io["count"] -= 1

    def factory(port, baudrate=115200, timeout=2.5, dsrdtr=False, rtscts=False, **kwargs):
        return _FakeSerialPort(
            port,
            baudrate=baudrate,
            timeout=timeout,
            dsrdtr=dsrdtr,
            rtscts=rtscts,
            on_io=on_io,
            responses={
                "STEP": [b'{"step":1,"t_s":10.0,"ok":true}\n'],
                "STATUS?": [b'{"role":"GATEWAY","mac":"AA:BB:CC:DD:EE:01"}\n'],
            },
        )

    _install_fake_serial(monkeypatch, factory)
    client = TestClient(app)

    def call_usb_step():
        r = client.post("/api/esp32/usb/step?dt=10.0")
        assert r.status_code == 200
        assert r.json()["ok"] is True

    def call_edge_status():
        r = client.get("/api/edge/status")
        assert r.status_code == 200
        assert r.json()["gateway"]["role"] == "GATEWAY"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = []
        for i in range(6):
            futs.append(pool.submit(call_usb_step if i % 2 == 0 else call_edge_status))
        for f in futs:
            f.result()

    assert active_io["max_concurrent"] == 1, f"Concurrent serial access detected: {active_io['max_concurrent']}"


def test_concurrent_production_serving_no_blocking_or_wifi_leak(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(
        app_module.device_manager,
        "pinn_params",
        {
            **app_module.device_manager.pinn_params,
            "wifi_ssid": "SecretLabWiFi",
            "wifi_host_ip": "192.168.1.99",
        },
    )

    client = TestClient(app)
    sim_pinn_payload = {
        "name": "ConcurrentPINN",
        "parent_body": "Earth",
        "mass": 4.0,
        "drag_area": 0.03,
        "cd": 2.2,
        "altitude_km": 550.0,
        "eccentricity": 0.0012,
        "inclination_deg": 53.0,
        "raan_deg": 45.0,
        "arg_periapsis_deg": 0.0,
        "true_anomaly_deg": 0.0,
        "propagation_mode": "pinn_local",
    }
    sim_rk_payload = {**sim_pinn_payload, "name": "ConcurrentRK45", "propagation_mode": "rk45"}

    def run_sim(payload):
        r = client.post("/simulate", json=payload)
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["trajectory"]["t"]) > 10
        return body

    def fetch_page(path):
        r = client.get(path)
        assert r.status_code == 200, f"{path} failed: {r.status_code}"
        return r

    pages = ["/", "/simulator", "/docs", "/edge", "/edge-console", "/dissertation"]

    with ThreadPoolExecutor(max_workers=10) as pool:
        sim_futs = [
            pool.submit(run_sim, sim_pinn_payload),
            pool.submit(run_sim, sim_rk_payload),
            pool.submit(run_sim, sim_pinn_payload),
        ]
        page_futs = [pool.submit(fetch_page, p) for p in pages]
        edge_fut = pool.submit(fetch_page, "/api/edge/status")
        usb_fut = pool.submit(fetch_page, "/api/esp32/usb/status")

        for f in sim_futs + page_futs:
            f.result()

        edge_data = edge_fut.result().json()
        assert edge_data["environment"] == "production"
        assert "ssid" not in edge_data["gateway"]
        assert "host_ip" not in edge_data["gateway"]
        assert edge_data["pinn_params"]["wifi_ssid"] == ""
        assert edge_data["pinn_params"]["wifi_host_ip"] == "127.0.0.1"

        usb_data = usb_fut.result().json()
        assert usb_data["available"] is False
        assert usb_data["mode"] == "web_serial_only"


@pytest.mark.skipif(not os.path.exists("/dev/ttyUSB0"), reason="/dev/ttyUSB0 hardware not attached")
def test_live_esp32_usb_hardware_if_attached(monkeypatch):
    """Live hardware check when /dev/ttyUSB0 is present; skips cleanly if busy/unresponsive."""
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    client = TestClient(app)

    status_resp = client.get("/api/esp32/usb/status")
    assert status_resp.status_code == 200
    status_json = status_resp.json()
    assert status_json["available"] is True
    assert status_json["mode"] == "backend_serial"

    r_reset = client.post("/api/esp32/usb/reset")
    if r_reset.status_code in (502, 503):
        # Attached USB serial device may be busy or running non-OTA-PINN firmware
        detail = r_reset.json().get("detail", "")
        assert isinstance(detail, str) and len(detail) > 0
        pytest.skip(f"/dev/ttyUSB0 present but unresponsive/busy for RESET: {detail}")

    assert r_reset.status_code == 200
    assert isinstance(r_reset.json(), dict)

    r_step = client.post("/api/esp32/usb/step?dt=10.0")
    assert r_step.status_code == 200
    step_json = r_step.json()
    assert "t_s" in step_json or "step" in step_json

    r_blink = client.post("/api/esp32/usb/blink")
    assert r_blink.status_code == 200
    assert r_blink.json().get("blinked") is True
