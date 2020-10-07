# Use these lines in ipython to do aligning
from opticalsimulator import RealSLMDevice, VimbaCamera
import  numpy as np

slm1 = RealSLMDevice(1)
slm2 = RealSLMDevice(2, use_mirror=True)
cam = VimbaCamera(0, exposure_time=150)

slm1.normal(); slm2.normal(); cam.show_image()  # This is for reference (in colorbar) of max light we expect
slm1.not_rand_range(640, 740, 240, 510); cam.show_image()  # can see that we don't capture all the light
slm1.not_rand_range(630, 780, 240, 510); cam.show_image()  # now we do capture 90% of all the light

# Here we see that opposite phases on slms fix each other.
A=2*np.pi*np.random.rand(17, 17); slm1.update_phase_in_active(A, active_mask_slice=np.index_exp[240:510, 640:740]); slm2.update_phase_in_active(2*np.pi-np.fliplr(A), active_mask_slice = np.index_exp[312:582, 363:463]); cam.show_image()

# The problem is that if we fix line 11 to capture all the light - this doesn't quite work anymore...
A=2*np.pi*np.random.rand(17, 17); slm1.update_phase_in_active(A, active_mask_slice=np.index_exp[240:510, 630:780]); slm2.update_phase_in_active(2*np.pi-np.fliplr(A), active_mask_slice = np.index_exp[312:582, 353:503]); cam.show_image()
# Seems like a problem we might understand being physically in the lab...


# Here you see that a strong diffuser still leaves us with a lot of DC
A=2*np.pi*np.random.rand(17, 17); slm1.update_phase_in_active(A, active_mask_slice=np.index_exp[240:510, 640:740]); cam.show_image()

# And now much less
A=2*np.pi*np.random.rand(17, 17); slm1.update_phase_in_active(A, active_mask_slice=np.index_exp[240:510, 630:780]); cam.show_image()


# TODO: understand weird thing with the 640:740 -> 630:780 change
# TODO: make sure we get all the light also on second SLM (like in line 11, but with slm2)
