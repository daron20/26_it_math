"""Windows 메타데이터 등록 — 카메라를 연결한 상태에서 1회 (다른 카메라를 연결하면 다시).

관리자 권한 창이 뜨면 [예]. 미등록이면 프레임 타임스탬프가 이상해져 Color · Depth 동기화가 맞지 않는다.
pyorbbecsdk2 패키지에 들어 있는 setup_env.py (→ obsensor_metadata_win10.ps1 -op install_all)를 실행한다.

실행:  python setup_metadata.py
"""
import os
import subprocess
import sys

import pyorbbecsdk

script = os.path.join(os.path.dirname(pyorbbecsdk.__file__), "shared", "setup_env.py")
if not os.path.isfile(script):
    print("setup_env.py를 찾지 못함:", script)
    print("pyorbbecsdk2 설치 확인: python -c \"import pyorbbecsdk as ob; print(ob.__version__)\"")
    sys.exit(1)
sys.exit(subprocess.call([sys.executable, script, *sys.argv[1:]]))
