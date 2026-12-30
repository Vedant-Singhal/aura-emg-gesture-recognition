"""Build the single-file Kaggle kernel.

python build.py      -> livefeat.py + main_cv.py                       (round 1)
python build.py 2    -> livefeat.py + common part of main_cv.py + main_cv2.py (round 2)
"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(H, "..", "livefeat.py"), encoding="utf-8").read()
main = open(os.path.join(H, "main_cv.py"), encoding="utf-8").read()
if len(sys.argv) > 1 and sys.argv[1] == "2":
    cut = "OOF, REP = {}, {}\n"
    assert cut in main
    main = main.split(cut)[0] + cut + open(os.path.join(H, "main_cv2.py"), encoding="utf-8").read()
open(os.path.join(H, "aura_live_cv.py"), "w", encoding="utf-8").write(src + "\n" + main)
print("built aura_live_cv.py", "(round 2)" if len(sys.argv) > 1 else "")
