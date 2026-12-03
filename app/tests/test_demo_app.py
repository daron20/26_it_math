# -*- coding: utf-8 -*-
"""
test_demo_app.py — demo_app.py 를 창 없이 시험한다 (카메라 없이도 됨).
  python test_demo_app.py            # 결과 그림은 debug_out/demo_app/ 에 저장
시험 내용: 카메라 없음 화면 → 가상 카메라 라이브 → 분석 켜기 → 촬영 저장 → 저장 영상 재생 → 마우스 버튼.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import config
from demo_app import App
from demo_util import demo_out
from source import imwrite_kr, load_recording, save_recording


def check(cond, msg):
    print(("  OK  " if cond else " FAIL ") + msg)
    if not cond:
        sys.exit(1)


def spin(app, n=5):
    for _ in range(n):
        app.tick()


def main():
    out = demo_out("demo_app")
    if not Path(config.FONT_PATH).exists():                      # 윈도우가 아니면 한글 폰트를 찾아 쓴다 (그림 확인용)
        for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
            if Path(cand).exists():
                config.FONT_PATH = cand
                break
    tmp = Path(tempfile.mkdtemp())
    config.RECORD_DIR = tmp / "recordings"

    print("[1] 카메라 없음 화면")
    app = App(fake=False)
    app.connect()
    check(app.mode == "NO_CAMERA" and app.cam_msg, f"연결 실패 → NO_CAMERA ({app.cam_msg[:50]})")
    img = app.render()
    check(img.shape == (720, 1280, 3), "화면 크기 1280x720")
    imwrite_kr(out / "1_no_camera.png", img)
    app.handle("c")                                         # 카메라 없을 때 촬영 눌러도 죽지 않아야 함
    check(not config.RECORD_DIR.exists(), "카메라 없음 → 촬영해도 저장 안 됨")
    app.handle("p")                                         # 저장된 영상 없음
    check(app.mode == "NO_CAMERA", "저장된 영상 없음 → 안내만 하고 그대로")
    app.analyzer.stop()

    print("[2] 가상 카메라 라이브")
    app = App(fake=True)
    app.connect()
    spin(app, 8)
    check(app.mode == "LIVE" and app.frame is not None, "LIVE · 프레임 수신")
    imwrite_kr(out / "2_live.png", app.render())

    print("[3] 분석 켜기 (별도 스레드)")
    app.handle("a")
    t0 = time.time()
    while app.analyzer.state != "켜짐" or not app.analyzer.results:
        spin(app, 1)
        if app.analyzer.state == "오류":
            check(False, "분석 오류: " + app.analyzer.error)
        if time.time() - t0 > 60:
            check(False, "분석 결과가 안 나옴")
    check(len(app.analyzer.results) > 0, f"분석 결과 {len(app.analyzer.results)}개")
    imwrite_kr(out / "3_live_analysis.png", app.render())

    print("[3b] 물체가 많을 때 목록 넘김 · 선택 강조")
    base = list(app.analyzer.results)
    app.analyzer.enabled = False                            # 시험용으로 결과를 30개로 늘려서 확인
    time.sleep(0.3)
    app.analyzer.state = "켜짐"
    app.analyzer.results = (base * 6)[:30]
    app.render()
    check(len(app.row_rects) == 10, "한 번에 10줄만 보임")
    app.handle("]")
    check(app.list_off == 10, "] → 다음 10개")
    app.handle("]"); app.handle("]")
    check(app.list_off == 20, "끝에서 멈춤 (21~30번)")
    app.render()
    check(app.row_rects[0][0] == 20, "목록 첫 줄이 21번")
    i, (x0, y0, x1, y1) = app.row_rects[2]
    app.on_mouse(cv2.EVENT_LBUTTONDOWN, 500, (y0 + y1) // 2, 0, None)
    check(app.sel == i == 22, "줄 클릭 → 23번 선택")
    imwrite_kr(out / "3b_list_scroll.png", app.render())
    app.on_mouse(cv2.EVENT_MOUSEWHEEL, 500, 500, 120 << 16, None)      # 윈도우는 휠 값을 flags 위쪽 16비트에 담아 보냄
    check(app.list_off < 20, "휠 위로 → 목록이 위로")
    app.handle("x")
    check(app.sel is None, "X → 선택 해제")
    app.analyzer.results = base
    app.analyzer.enabled = True

    print("[4] 촬영 저장")
    d = app.capture()
    names = sorted(p.name for p in d.iterdir())
    check(names == sorted(["rgb.png", "depth.png", "depth_visualization.png", "detection.json", "metadata.json"]), f"저장 파일 {names}")
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    det = json.loads((d / "detection.json").read_text(encoding="utf-8"))
    check(det["analysis_on"] and len(det["objects"]) > 0, f"detection.json 물체 {len(det['objects'])}개")
    depth_back = cv2.imdecode(np.fromfile(str(d / "depth.png"), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    check(depth_back.dtype == np.uint16 and np.array_equal(depth_back, app.frame.depth), "depth.png 가 16비트 mm 그대로")
    fr = load_recording(d)
    check(len(fr) == 1 and np.allclose(fr[0].K, app.frame.K), "저장 폴더를 load_recording 으로 다시 읽음 (K 일치)")
    app.handle("c")
    check(len(list(config.RECORD_DIR.iterdir())) == 2, "두 번째 촬영은 다음 번호 폴더")

    print("[5] 저장된 영상 재생")
    save_recording(app.cam.frames, config.RECORD_DIR / "scene_test.npz")
    app.handle("p")
    check(app.mode == "REPLAY", "P → REPLAY")
    spin(app, 3)
    imwrite_kr(out / "5_replay.png", app.render())
    app.handle("n")
    check(app.mode == "REPLAY", "N → 다음 영상")
    app.handle("c")
    check(len(list(config.RECORD_DIR.iterdir())) == 3, "재생 중에는 촬영 안 됨")
    app.handle("p")
    check(app.mode == "LIVE", "다시 P → LIVE 로 복귀")

    print("[6] 마우스 버튼 / 표시 토글 / 화면 고정")
    spin(app, 2)
    app.render()
    x0, y0, x1, y1 = app.btn_rects["d"]
    app.on_mouse(cv2.EVENT_LBUTTONDOWN, (x0 + x1) // 2, (y0 + y1) // 2, 0, None)
    check(app.show["d"] is False, "Depth 버튼 클릭 → OFF")
    imwrite_kr(out / "6_depth_off.png", app.render())
    app.handle("d")
    app.handle("f")
    fid = app.frame_id
    spin(app, 3)
    check(app.frozen and app.frame_id == fid, "화면 고정 → 프레임 갱신 멈춤")
    app.handle("f")
    app.handle("q")
    check(app.quit, "Q → 종료 신호")
    app.analyzer.stop()
    print(f"\n모든 시험 통과. 그림: {out}")


if __name__ == "__main__":
    main()
