"""Pack the training windows into live_windows.npz, the input of the live-model CV kernel.

Usage: python live/cv/export_windows.py
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from exp_window import load

emg, y, sess, shift = load()
off = np.concatenate([[0], np.cumsum([len(e) for e in emg])])
np.savez(os.path.join(HERE, "live_windows.npz"), emg=np.concatenate(emg), off=off, y=y, sess=sess.astype(str), shift=shift)
print("windows", len(y))
