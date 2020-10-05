import matplotlib.pyplot as plt
from opticalsimulator.results import ScanResult

import os
import sys

path = sys.argv[1]
name = os.path.basename(path)

r = ScanResult()
r.loadfrom(path)
r.show(False, title=name)
plt.show()
