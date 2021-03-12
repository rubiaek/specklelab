import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

from opticallab.projects.ronen.results import ScanResult

try:
    mpl.use('QT5Agg')
except ImportError:
    print("Can't use QT5Agg as matploblib backend")

path = sys.argv[1]
name = os.path.basename(path)

r = ScanResult()
r.loadfrom(path)
r.show(True, title=name)
plt.show()
