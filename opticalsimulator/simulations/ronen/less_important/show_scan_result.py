import matplotlib.pyplot as plt
from opticalsimulator.results import ScanResult

import sys

path = sys.argv[1]

r = ScanResult()
r.loadfrom(path)
r.show(False)
plt.show()
