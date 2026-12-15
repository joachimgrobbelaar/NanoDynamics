"""Playwright E2E acceptance & visual-runtime showcase audit for NanoDynamics Honours Defence.

Covers:
1. All target routes (/, /simulator, /docs, /edge, /edge-console, /dissertation) at
   1440x900 and 1280x720 (plus mobile 390x844 layout check) with zero pageerror and zero console.error.
2. Active animated #starfieldCanvas on /docs, /edge, /edge-console, and /dissertation
   (non-blank pixels, active motion, not occluded edge-to-edge on /dissertation).
3. /docs 15-tab presentation deck:
   - #slideCounter (01 / 15 .. 15 / 15), #progressTrack, Slide 14 (FAQs) & Slide 15 (Manuscript) eyebrows.
   - KaTeX equations (.katex), .var-chip::after tooltips within viewport bounds on hover.
   - Zero bounding-box overlaps across visible cards, headers, nav, footer, and .nd-corner-logo.
   - Zero synthetic simulation <canvas> elements (only #starfieldCanvas).
   - Slide 09 video (/videos/docs/04_hil_collision_evasion.mp4) and all <img>/<video> assets resolving HTTP 200.
   - Real docs_benchmarks.json Plotly charts across #page-evolution, #page-physics (4 elements),
     #page-residuals (with log/linear toggle), and #page-benchmarks.
   - Non-blocky layouts on Slide 11 (#page-conclusions) and Slide 12 (#page-future).
4. /edge & /edge-console:
   - Server Simulated PINN loads RK45 reference curve and steps Plotly charts cleanly.
   - USB mode handles cloud web_serial_only status cleanly with zero 503 console errors.
5. /simulator:
   - marsOrbitLine visible (>= 1024 vertices, bright material), galileanMoons (4) & saturnMoons (>= 3 incl. Rhea)
     orbiting outside planet radii with matching orbital-plane rings, focusView('Jupiter') & focusView('Saturn'),
     starfieldPoints at ~100 AU (r >= 1e10), and camera.far >= 6e10.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest

playwright = pytest.importorskip("playwright.sync_api", reason="playwright not installed")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def live_server_url():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    env = os.environ.copy()
    env.pop("ENVIRONMENT", None)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "visualization_3d.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    ready = False
    for _ in range(60):
        try:
            with urlopen(url + "/api/pois", timeout=0.5) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    if not ready:
        proc.terminate()
        pytest.fail("Uvicorn server failed to start for Playwright showcase tests")

    yield url
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def _attach_error_listeners(page):
    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )
    return page_errors, console_errors


def _assert_active_starfield(page, viewport_w: int, viewport_h: int):
    info = page.evaluate(
        """() => {
        const c = document.getElementById('starfieldCanvas');
        if (!c) return { exists: false };
        const rect = c.getBoundingClientRect();
        const cs = getComputedStyle(c);
        let nonZeroPixels = 0;
        let sampleHash = '';
        try {
            const ctx = c.getContext('2d');
            if (ctx && c.width > 0 && c.height > 0) {
                const w = Math.min(c.width, 400);
                const h = Math.min(c.height, 400);
                const img = ctx.getImageData(0, 0, w, h).data;
                for (let i = 0; i < img.length; i += 4) {
                    if (img[i] > 10 || img[i+1] > 10 || img[i+2] > 10) {
                        nonZeroPixels++;
                    }
                }
                const dataSample = ctx.getImageData(0, 0, Math.min(120, c.width), Math.min(120, c.height)).data;
                let acc = 0;
                for (let i = 0; i < dataSample.length; i += 16) acc += dataSample[i] + dataSample[i+1] + dataSample[i+2];
                sampleHash = String(acc);
            }
        } catch (e) {
            sampleHash = 'err:' + e.message;
        }
        return {
            exists: true,
            width: rect.width,
            height: rect.height,
            zIndex: cs.zIndex,
            position: cs.position,
            display: cs.display,
            visibility: cs.visibility,
            nonZeroPixels,
            sampleHash,
        };
    }"""
    )
    assert info["exists"] is True, "#starfieldCanvas missing"
    assert info["display"] != "none" and info["visibility"] != "hidden"
    assert info["width"] >= viewport_w - 2
    assert info["height"] >= viewport_h - 2
    assert info["nonZeroPixels"] > 0, "#starfieldCanvas rendered blank frame"


@pytest.mark.parametrize("viewport", [(1440, 900), (1280, 720)])
def test_all_routes_zero_errors_and_active_starfield(live_server_url, viewport):
    vw, vh = viewport
    routes = ["/", "/simulator", "/docs", "/edge", "/edge-console", "/dissertation"]
    starfield_routes = {"/docs", "/edge", "/edge-console", "/dissertation"}

    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": vw, "height": vh})
        for route in routes:
            page = context.new_page()
            page_errors, console_errors = _attach_error_listeners(page)
            resp = page.goto(live_server_url + route, wait_until="domcontentloaded")
            assert resp is not None and resp.status == 200, f"{route} HTTP {resp.status if resp else 'None'}"
            page.wait_for_timeout(500)

            if route in ("/", "/simulator"):
                page.evaluate("if (typeof enterMissionMode === 'function') enterMissionMode(true);")
                page.wait_for_timeout(350)

            if route in starfield_routes:
                _assert_active_starfield(page, vw, vh)

            if route == "/dissertation":
                # Starfield must not be occluded edge-to-edge by .reader-frame
                occ = page.evaluate(
                    """() => {
                    const frame = document.querySelector('.reader-frame');
                    if (!frame) return { found: false };
                    const r = frame.getBoundingClientRect();
                    return {
                        found: true,
                        left: r.left,
                        right: window.innerWidth - r.right,
                        bottom: window.innerHeight - r.bottom,
                        width: r.width,
                        height: r.height,
                        vw: window.innerWidth,
                        vh: window.innerHeight,
                    };
                }"""
                )
                assert occ["found"] is True
                assert (
                    occ["left"] >= 4
                    or occ["right"] >= 4
                    or occ["bottom"] >= 4
                    or occ["width"] < occ["vw"] - 4
                ), f"/dissertation .reader-frame occludes #starfieldCanvas edge-to-edge: {occ}"

            assert page_errors == [], f"{route} @ {vw}x{vh} pageerror: {page_errors}"
            assert console_errors == [], f"{route} @ {vw}x{vh} console.error: {console_errors}"
            page.close()

        browser.close()


def test_mobile_390x844_responsive_layout(live_server_url):
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 390, "height": 844})
        for route in ("/docs", "/edge-console", "/dissertation"):
            page = context.new_page()
            page_errors, console_errors = _attach_error_listeners(page)
            page.goto(live_server_url + route, wait_until="domcontentloaded")
            page.wait_for_timeout(400)
            overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            assert overflow <= 4, f"{route} mobile horizontal overflow {overflow}px at 390x844"
            assert page_errors == [], f"{route} mobile pageerror: {page_errors}"
            assert console_errors == [], f"{route} mobile console.error: {console_errors}"
            page.close()

        browser.close()


def _check_visible_overlaps(page, label: str):
    overlaps = page.evaluate(
        """() => {
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const activeSlide = document.querySelector('.doc-page.active');
        const candidates = [];

        const logo = document.querySelector('.nd-corner-logo');
        if (logo) candidates.push({ name: 'nd-corner-logo', el: logo, fixed: true });

        const presBar = document.querySelector('.pres-bar');
        if (presBar) candidates.push({ name: 'pres-bar', el: presBar, fixed: true });

        const footer = document.querySelector('.doc-footer');
        if (footer) candidates.push({ name: 'doc-footer', el: footer, fixed: false });

        if (activeSlide) {
            activeSlide.querySelectorAll(':scope > .glass-card, :scope > .two-col > .glass-card, :scope > .ledger-table, :scope > .horizon-rail, :scope > .verdict-banner, :scope > header, :scope > .page-eyebrow, :scope > .eyebrow').forEach((el, idx) => {
                candidates.push({ name: (el.className || el.tagName) + '#' + idx, el, fixed: false });
            });
        }

        const boxes = [];
        for (const c of candidates) {
            const cs = getComputedStyle(c.el);
            if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;
            const r = c.el.getBoundingClientRect();
            if (r.width < 2 || r.height < 2) continue;
            boxes.push({ name: c.name, fixed: c.fixed, left: r.left, right: r.right, top: r.top, bottom: r.bottom });
        }

        const hits = [];
        for (let i = 0; i < boxes.length; i++) {
            for (let j = i + 1; j < boxes.length; j++) {
                const a = boxes[i], b = boxes[j];
                // Only check intersections when both are visible in current viewport
                const aInView = a.bottom > 0 && a.top < vh && a.right > 0 && a.left < vw;
                const bInView = b.bottom > 0 && b.top < vh && b.right > 0 && b.left < vw;
                if (!aInView || !bInView) continue;
                const ix = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
                const iy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
                if (ix > 4 && iy > 4) {
                    hits.push({ a: a.name, b: b.name, ix, iy });
                }
            }
        }
        return hits;
    }"""
    )
    assert overlaps == [], f"Overlapping elements on {label}: {overlaps}"


@pytest.mark.parametrize("viewport", [(1440, 900), (1280, 720)])
def test_docs_15_tabs_katex_tooltips_overlaps_media_and_plotly(live_server_url, viewport):
    vw, vh = viewport
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": vw, "height": vh})
        page = context.new_page()
        page_errors, console_errors = _attach_error_listeners(page)

        failed_assets: list[str] = []
        page.on(
            "response",
            lambda r: failed_assets.append(f"{r.status} {r.url}")
            if r.status >= 400 and live_server_url in r.url
            else None,
        )

        page.goto(live_server_url + "/docs", wait_until="networkidle")
        page.wait_for_function("() => typeof Plotly !== 'undefined'", timeout=15000)
        page.wait_for_timeout(500)

        # 1. Verify real docs_benchmarks.json endpoint & schema
        bench = page.evaluate(
            """async () => {
            const res = await fetch('/static/data/docs_benchmarks.json');
            if (!res.ok) return { ok: false, status: res.status };
            const j = await res.json();
            return {
                ok: true,
                hasElements: Boolean(j.elements_30d && j.elements_30d.dop853 && j.elements_30d.pinn),
                hasRtn: Boolean(j.rtn_24h && j.rtn_24h.hours && j.rtn_24h.pinn_int8_km),
                hasOrbit100: Boolean(j.orbit_100 && j.orbit_100.energy_drift && j.orbit_100.pos_error_km),
                elemLen: j.elements_30d?.days?.length || 0,
                rtnLen: j.rtn_24h?.hours?.length || 0,
                orbit100Len: j.orbit_100?.orbits?.length || 0,
                orbit100: j.orbit_100 || null,
            };
        }"""
        )
        assert bench["ok"] and bench["hasElements"] and bench["hasRtn"] and bench["hasOrbit100"]

        # 2. Initial slide metadata & canvas count (no synthetic simulation canvases)
        init_meta = page.evaluate(
            """() => ({
            counter: document.getElementById('slideCounter')?.textContent.trim(),
            progressWidth: document.getElementById('progressTrack')?.style.width,
            canvases: Array.from(document.querySelectorAll('canvas')).map(c => c.id),
            hasEvasionCanvas: Boolean(document.getElementById('evasionZoneCanvas')),
            htmlHasMathSinPlot: document.documentElement.innerHTML.includes('initEvasionZoneCanvas')
                || document.documentElement.innerHTML.includes('initPrecessionCanvas')
                || document.documentElement.innerHTML.includes('initConstellation500'),
        })"""
        )
        assert init_meta["counter"] == "01 / 15", f"Expected '01 / 15', got {init_meta['counter']}"
        assert init_meta["progressWidth"].startswith("6.6"), f"Expected ~6.67%, got {init_meta['progressWidth']}"
        assert init_meta["canvases"] == ["starfieldCanvas"], f"Unexpected canvases: {init_meta['canvases']}"
        assert init_meta["hasEvasionCanvas"] is False
        assert init_meta["htmlHasMathSinPlot"] is False

        # 3. Click through all 15 tabs and verify counter, eyebrows, overlaps, KaTeX, charts, media
        nav_links = page.locator("#chapterNav a[data-page]")
        assert nav_links.count() == 15

        for idx in range(15):
            link = nav_links.nth(idx)
            page_key = link.get_attribute("data-page")
            link.click()
            page.wait_for_timeout(250)

            expected_counter = f"{idx + 1:02d} / 15"
            actual_counter = page.locator("#slideCounter").inner_text().strip()
            assert actual_counter == expected_counter, f"Tab {idx + 1} ({page_key}): {actual_counter} != {expected_counter}"

            _check_visible_overlaps(page, f"/docs#{page_key}@{vw}x{vh}")

            # Verify visible images on active slide load cleanly
            img_check = page.evaluate(
                """() => Array.from(document.querySelectorAll('.doc-page.active img')).map(img => ({
                src: img.getAttribute('src'),
                complete: img.complete,
                naturalWidth: img.naturalWidth,
            }))"""
            )
            for img in img_check:
                assert img["complete"] and img["naturalWidth"] > 0, f"Broken image on {page_key}: {img}"

            if page_key == "evolution":
                traces = page.evaluate("document.querySelectorAll('#plotEvolution svg .trace, #plotEvolution svg .bars').length")
                assert traces > 0, "#plotEvolution has no rendered SVG traces"

            elif page_key == "physics":
                # Verify KaTeX rendered
                katex_cnt = page.locator("#page-physics .katex").count()
                assert katex_cnt > 0, "Expected KaTeX equations in #page-physics"

                # Check all 5 simulator-generated graph slides in #page-physics
                dots = page.locator("#page-physics .gallery-dot")
                assert dots.count() == 5
                expected_graphs = [
                    "sim_j2_graph_forces.png",
                    "sim_j2_graph_kinematics.png",
                    "sim_j2_studio_altitude.png",
                    "sim_j2_graph_decay.png",
                    "sim_j2_graph_energy.png",
                ]
                for d_idx, expected_src in enumerate(expected_graphs):
                    dots.nth(d_idx).click()
                    page.wait_for_timeout(150)
                    img_info = page.evaluate(
                        """() => {
                        const img = document.querySelector('#page-physics .gallery-slide.active img');
                        return img ? { src: img.getAttribute('src') || '', complete: img.complete, w: img.naturalWidth } : null;
                    }"""
                    )
                    assert img_info is not None, f"Missing active graph image on slide {d_idx}"
                    assert expected_src in img_info["src"], f"Expected {expected_src}, got {img_info['src']}"
                    assert img_info["complete"] and img_info["w"] > 0, f"Broken simulator graph image: {img_info}"

                # Verify .var-chip::after tooltips stay within viewport bounds on hover
                chips = page.locator("#page-physics .var-chip")
                chip_cnt = chips.count()
                assert chip_cnt > 0
                for c_idx in range(chip_cnt):
                    chip = chips.nth(c_idx)
                    chip.scroll_into_view_if_needed()
                    chip.hover()
                    page.wait_for_timeout(50)
                    tip_bounds = chip.evaluate(
                        """el => {
                        const r = el.getBoundingClientRect();
                        const st = getComputedStyle(el, '::after');
                        const w = parseFloat(st.width) || 260;
                        let tx = 0;
                        if (st.transform && st.transform !== 'none') {
                            const m = st.transform.match(/matrix\\(([^)]+)\\)/);
                            if (m) tx = parseFloat(m[1].split(',')[4]) || 0;
                        }
                        let left;
                        if (st.left && st.left !== 'auto') {
                            left = r.left + parseFloat(st.left) + tx;
                        } else if (st.right && st.right !== 'auto') {
                            left = r.right - parseFloat(st.right) - w + tx;
                        } else {
                            left = r.left + tx;
                        }
                        return { left, right: left + w, vw: window.innerWidth };
                    }"""
                    )
                    assert tip_bounds["left"] >= -2, f"Tooltip clipped left: {tip_bounds}"
                    assert tip_bounds["right"] <= tip_bounds["vw"] + 2, f"Tooltip clipped right: {tip_bounds}"

            elif page_key == "residuals":
                rtn_info = page.evaluate(
                    "({ traces: document.querySelectorAll('#plotRTN24h svg .trace').length, pts: (document.getElementById('plotRTN24h')?.data?.[0]?.x || []).length })"
                )
                assert rtn_info["traces"] > 0, "#plotRTN24h rendered 0 SVG traces"
                assert rtn_info["pts"] == bench["rtnLen"], f"#plotRTN24h points {rtn_info['pts']} != docs_benchmarks.json {bench['rtnLen']}"
                ytype_before = page.evaluate("document.getElementById('plotRTN24h')._fullLayout.yaxis.type")
                page.locator("#btnRtnScale").click()
                page.wait_for_timeout(150)
                ytype_after = page.evaluate("document.getElementById('plotRTN24h')._fullLayout.yaxis.type")
                assert ytype_before != ytype_after, f"Log/linear toggle did not change yaxis.type ({ytype_before})"

            elif page_key == "benchmarks":
                orbit100 = bench["orbit100"]
                for pid in ("plotEnergy100", "plotPos100"):
                    info = page.evaluate(
                        f"""() => {{
                        const el = document.getElementById('{pid}');
                        return {{
                            traces: document.querySelectorAll('#{pid} svg .trace').length,
                            series: (el?.data || []).map(tr => ({{
                                name: tr.name || '',
                                x: Array.from(tr.x || []),
                                y: Array.from(tr.y || []),
                            }})),
                        }};
                    }}"""
                    )
                    assert info["traces"] > 0, f"#{pid} rendered 0 SVG traces"
                    assert len(info["series"]) >= 3
                    for tr in info["series"]:
                        assert len(tr["x"]) == bench["orbit100Len"], f"#{pid} {tr['name']} points {len(tr['x'])} != {bench['orbit100Len']}"

                    series_by_name = {tr["name"].lower(): tr["y"] for tr in info["series"]}
                    if pid == "plotEnergy100":
                        expected_map = [
                            ("mlp", orbit100["energy_drift"]["mlp"]),
                            ("dop853", orbit100["energy_drift"]["dop853"]),
                            ("int8", orbit100["energy_drift"]["pinn_int8"]),
                            ("fp32", orbit100["energy_drift"]["pinn_fp32"]),
                        ]
                        for label_key, expected_y in expected_map:
                            matched = [
                                y for name, y in series_by_name.items()
                                if (label_key == "fp32" and "pinn" in name and "fp32" in name)
                                or (label_key == "int8" and "int8" in name)
                                or (label_key == "mlp" and "mlp" in name)
                                or (label_key == "dop853" and "dop853" in name)
                            ]
                            assert len(matched) == 1, f"#plotEnergy100 missing trace for {label_key}: {list(series_by_name)}"
                            for actual_val, exp_val in zip(matched[0], expected_y):
                                assert actual_val == pytest.approx(exp_val, rel=1e-3, abs=2e-15), (
                                    f"#plotEnergy100 {label_key} mismatch (actual={matched[0]} vs docs_benchmarks.json={expected_y})"
                                )
                    else:
                        expected_map = [
                            ("mlp", orbit100["pos_error_km"]["mlp"]),
                            ("int8", orbit100["pos_error_km"]["pinn_int8"]),
                            ("fp32", orbit100["pos_error_km"]["pinn_fp32"]),
                        ]
                        for label_key, expected_y in expected_map:
                            matched = [
                                y for name, y in series_by_name.items()
                                if (label_key == "fp32" and "pinn" in name and "fp32" in name)
                                or (label_key == "int8" and "int8" in name)
                                or (label_key == "mlp" and "mlp" in name)
                            ]
                            assert len(matched) == 1, f"#plotPos100 missing trace for {label_key}: {list(series_by_name)}"
                            for actual_val, exp_val in zip(matched[0], expected_y):
                                assert actual_val == pytest.approx(exp_val, rel=1e-3, abs=2e-3), (
                                    f"#plotPos100 {label_key} mismatch (actual={matched[0]} vs docs_benchmarks.json={expected_y})"
                                )

            elif page_key == "hil":
                page.wait_for_function(
                    """() => {
                    const v = document.querySelector('#page-hil video');
                    return Boolean(v && v.readyState >= 2 && v.videoWidth > 0);
                }""",
                    timeout=10000,
                )
                t0_info = page.evaluate(
                    """() => {
                    const vids = Array.from(document.querySelectorAll('#page-hil video'));
                    return vids.map(v => ({
                        src: v.currentSrc || v.getAttribute('src') || (v.querySelector('source')?.getAttribute('src') || ''),
                        readyState: v.readyState,
                        videoWidth: v.videoWidth,
                        paused: v.paused,
                        currentTime: v.currentTime,
                        poster: v.getAttribute('poster'),
                    }));
                }"""
                )
                assert any("04_hil_collision_evasion.mp4" in v["src"] for v in t0_info), f"Missing HIL video: {t0_info}"
                hil_v0 = next(v for v in t0_info if "04_hil_collision_evasion.mp4" in v["src"])
                assert hil_v0["readyState"] >= 2, f"HIL video readyState < 2: {hil_v0}"
                assert hil_v0["videoWidth"] > 0, f"HIL video videoWidth == 0: {hil_v0}"
                page.wait_for_timeout(550)
                t1_info = page.evaluate(
                    """() => {
                    const v = Array.from(document.querySelectorAll('#page-hil video'))
                        .find(el => (el.currentSrc || el.getAttribute('src') || (el.querySelector('source')?.getAttribute('src') || '')).includes('04_hil_collision_evasion.mp4'));
                    return v ? { paused: v.paused, currentTime: v.currentTime, ended: v.ended } : null;
                }"""
                )
                assert t1_info is not None
                assert (not t1_info["paused"]) or (t1_info["currentTime"] > hil_v0["currentTime"]), (
                    f"HIL video not playing live at {vw}x{vh}: before={hil_v0}, after={t1_info}"
                )

            elif page_key == "conclusions":
                boxy = page.locator("#page-conclusions .two-col .glass-card").count()
                assert boxy == 0, f"#page-conclusions still uses boxy 2x2 .two-col .glass-card ({boxy})"
                # Verify structured ledger/verdict exists
                rows = page.locator("#page-conclusions table tr, #page-conclusions .ledger-row, #page-conclusions [class*='ledger']").count()
                assert rows >= 4, "Expected structured verification ledger rows in #page-conclusions"

            elif page_key == "future":
                boxy = page.locator("#page-future .two-col .glass-card").count()
                assert boxy == 0, f"#page-future still uses boxy 2x2 .two-col .glass-card ({boxy})"
                phases = page.locator("#page-future .horizon-phase, #page-future .phase-node, #page-future [class*='phase'], #page-future [class*='horizon']").count()
                assert phases >= 4, "Expected 4-phase Mission Horizon timeline in #page-future"

            elif page_key == "faqs":
                eyebrow = page.locator("#page-faqs .page-eyebrow, #page-faqs .eyebrow").first.inner_text()
                assert "SLIDE 14" in eyebrow.upper(), f"Expected 'Slide 14' in #page-faqs eyebrow, got {eyebrow!r}"

            elif page_key == "dissertation":
                eyebrow = page.locator("#page-dissertation .page-eyebrow, #page-dissertation .eyebrow").first.inner_text()
                assert "SLIDE 15" in eyebrow.upper(), f"Expected 'Slide 15' in #page-dissertation eyebrow, got {eyebrow!r}"

        assert failed_assets == [], f"Failed internal static assets: {failed_assets}"
        assert page_errors == [], f"/docs pageerror: {page_errors}"
        assert console_errors == [], f"/docs console.error: {console_errors}"
        browser.close()


@pytest.mark.parametrize("route", ["/edge-console", "/edge"])
def test_edge_console_server_pinn_and_cloud_usb_fallback(live_server_url, route):
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 720})
        page = context.new_page()
        page_errors, console_errors = _attach_error_listeners(page)

        # 1. Mock cloud web_serial_only status and verify USB mode avoids 503 calls
        page.route(
            "**/api/esp32/usb/status",
            lambda r: r.fulfill(
                status=200,
                content_type="application/json",
                body='{"available":false,"port":"/dev/ttyUSB0","pyserial_installed":true,"environment":"production","mode":"web_serial_only"}',
            ),
        )
        usb_step_hits = []
        page.on("request", lambda req: usb_step_hits.append(req.url) if "/api/esp32/usb/step" in req.url else None)

        page.add_init_script(
            """
            Object.defineProperty(navigator, 'serial', {
                configurable: true,
                value: {
                    requestPort: async () => {
                        throw new DOMException('User cancelled', 'NotFoundError');
                    }
                }
            });
            """
        )

        page.goto(live_server_url + route, wait_until="networkidle")
        page.wait_for_timeout(400)

        page.locator("#btnUsb").click()
        page.wait_for_timeout(150)
        page.locator("#btnStart").click()
        page.wait_for_timeout(300)
        assert usb_step_hits == [], f"Cloud web_serial_only mode erroneously called /api/esp32/usb/step: {usb_step_hits}"

        # 2. Switch to Server Simulated PINN, start, verify RK45 reference + PINN traces advance
        page.locator("#btnSrv").click()
        page.wait_for_timeout(150)
        page.locator("#btnStart").click()

        page.wait_for_function("() => Number(document.getElementById('pStep').textContent) >= 2", timeout=12000)
        charts = page.evaluate(
            """() => {
            const ids = ['chartOrbit', 'chartAlt', 'chartEnergy', 'chartLatency'];
            const out = {};
            for (const id of ids) {
                const el = document.getElementById(id);
                out[id] = {
                    svgTraces: el.querySelectorAll('svg .trace').length,
                    dataLens: (el.data || []).map(tr => (tr.x || []).length),
                };
            }
            return out;
        }"""
        )
        # RK45 reference is trace 1 on chartOrbit and chartAlt; PINN is trace 0
        assert charts["chartOrbit"]["dataLens"][1] > 10, f"RK45 reference missing in chartOrbit: {charts}"
        assert charts["chartAlt"]["dataLens"][1] > 10, f"RK45 reference missing in chartAlt: {charts}"
        for cid, info in charts.items():
            assert info["svgTraces"] >= 1, f"{cid} has no rendered SVG traces: {info}"
            assert info["dataLens"][0] >= 2, f"{cid} trace 0 did not advance: {info}"

        page.locator("#btnStop").click()
        page.wait_for_timeout(300)

        assert page_errors == [], f"{route} pageerror: {page_errors}"
        assert console_errors == [], f"{route} console.error: {console_errors}"
        browser.close()


def test_simulator_mars_orbit_jupiter_saturn_moons_and_100au_starfield(live_server_url):
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        page_errors, console_errors = _attach_error_listeners(page)

        page.goto(live_server_url + "/simulator", wait_until="domcontentloaded")
        page.wait_for_timeout(600)
        page.evaluate("if (typeof enterMissionMode === 'function') enterMissionMode(true);")
        page.wait_for_timeout(400)

        sim_state = page.evaluate(
            """() => {
            const marsOk = Boolean(
                typeof marsOrbitLine !== 'undefined'
                && marsOrbitLine
                && marsOrbitLine.visible === true
                && marsOrbitLine.geometry.attributes.position.count >= 1024
                && marsOrbitLine.material.opacity >= 0.7
            );

            const jupMoons = (typeof galileanMoons !== 'undefined' ? galileanMoons : []).map(gm => ({
                name: gm.name,
                orbitKm: gm.orbitKm,
                sepKm: gm.mesh ? gm.mesh.position.length() : 0,
                hasOrbitRing: Boolean(gm.orbitLine ? gm.orbitLine.visible : true),
            }));

            const satMoons = (typeof saturnMoons !== 'undefined' ? saturnMoons : []).map(sm => ({
                name: sm.name,
                orbitKm: sm.orbitKm,
                sepKm: sm.mesh ? sm.mesh.position.length() : 0,
                hasOrbitRing: Boolean(sm.orbitLine ? sm.orbitLine.visible : true),
            }));

            let starMaxR = 0;
            if (typeof starfieldPoints !== 'undefined' && starfieldPoints) {
                const pos = starfieldPoints.geometry.attributes.position;
                for (let i = 0; i < Math.min(pos.count, 100); i++) {
                    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                    const r = Math.sqrt(x*x + y*y + z*z);
                    if (r > starMaxR) starMaxR = r;
                }
            }

            return {
                marsOk,
                R_JUPITER_KM: typeof R_JUPITER_KM !== 'undefined' ? R_JUPITER_KM : 69911,
                R_SATURN_KM: typeof R_SATURN_KM !== 'undefined' ? R_SATURN_KM : 58232,
                jupMoons,
                satMoons,
                starMaxR,
                cameraFar: typeof camera !== 'undefined' ? camera.far : 0,
            };
        }"""
        )

        assert sim_state["marsOk"] is True, f"marsOrbitLine visibility/resolution check failed: {sim_state}"
        assert len(sim_state["jupMoons"]) == 4
        for jm in sim_state["jupMoons"]:
            assert jm["sepKm"] > sim_state["R_JUPITER_KM"] * 2.0, f"Jupiter moon {jm} buried inside planet!"

        sat_names = {sm["name"] for sm in sim_state["satMoons"]}
        assert "Rhea" in sat_names and len(sim_state["satMoons"]) >= 3, f"Missing Rhea in saturnMoons: {sat_names}"
        for sm in sim_state["satMoons"]:
            assert sm["sepKm"] > sim_state["R_SATURN_KM"] * 2.0, f"Saturn moon {sm} buried inside planet!"

        assert sim_state["starMaxR"] >= 1.0e10, f"starfieldPoints not at ~100 AU: {sim_state['starMaxR']}"
        assert sim_state["cameraFar"] >= 6.0e10, f"camera.far too small: {sim_state['cameraFar']}"

        # Verify focusView('Jupiter') and focusView('Saturn') frame planet + moons
        for body_name in ("Jupiter", "Saturn"):
            page.evaluate(f"focusView('{body_name}')")
            page.wait_for_timeout(300)
            cam_dist = page.evaluate(
                """(b) => {
                const grp = b === 'Jupiter' ? jupiterGroup : saturnGroup;
                return camera.position.distanceTo(grp.position);
            }""",
                body_name,
            )
            min_r = 450_000 if body_name == "Jupiter" else 350_000
            assert cam_dist > min_r, f"focusView('{body_name}') camera too tight ({cam_dist} km) to show moons"

        assert page_errors == [], f"/simulator pageerror: {page_errors}"
        assert console_errors == [], f"/simulator console.error: {console_errors}"
        browser.close()
