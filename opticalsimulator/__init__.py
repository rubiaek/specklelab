import lazy_import

# Using lazy import on thorlabs_apt is important since just importing the module disables other programs
# (like Kinesis) from controlling the motors
lazy_import.lazy_module("thorlabs_apt")
lazy_import.lazy_module("vimba")
lazy_import.lazy_module("pco")
from opticalsimulator.elements import *
