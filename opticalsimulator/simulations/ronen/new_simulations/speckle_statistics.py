import numpy as np
import matplotlib.pyplot as plt
import cv2

from opticalsimulator.simulations.ronen.misc_utils import my_mesh


def ft2(g, x, y):
    """g(x, y) -> G(f_X, f_y) """

    assert x[len(x)//2] == 0, "x convention not right"
    assert y[len(y)//2] == 0, "y convention not right"

    N_x = len(x)
    N_y = len(y)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    df_x = 1/(N_x*dx)
    df_y = 1/(N_y*dy)
    f_x = np.arange(-N_x/2, N_x/2) * df_x
    f_y = np.arange(-N_y/2, N_y/2) * df_y

    # Mul my dx*dy for parseval
    G = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(g)))*dx*dy
    return G, f_x, f_y


def ift2(G, f_x, f_y):
    """ G(f_x, f_y) -> g(x, y) """
    assert f_x[len(f_x)//2] == 0, "f_x convention not right"
    assert f_y[len(f_y)//2] == 0, "f_y convention not right"

    N_fx = len(f_x)
    N_fy = len(f_y)
    df_x = f_x[1] - f_x[0]
    df_y = f_y[1] - f_y[0]

    x = np.fft.fftshift(np.fft.fftfreq(N_fx, df_x))
    y = np.fft.fftshift(np.fft.fftfreq(N_fy, df_y))

    # mul by df_x*df_y for parseval, and by N_fx, N_fy because of numpy's factor in ifft
    g = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(G))) * df_x * df_y * N_fx * N_fy

    return g, x, y


def prop_angular_spectrum_paraxial(g, x, y, k, L):
    """ This uses paraxial approximation, and excludes the global L*k phase """
    G, fx, fy = ft2(g, x, y)
    Fx, Fy = np.meshgrid(fx, fy)
    G2 = G * np.exp(-1j * ((2*np.pi*Fx)**2 + (2*np.pi*Fy)**2) * L / (2 * k))
    g2, _, _ = ift2(G2, fx, fy)
    return g2


def prop_angular_spectrum(g, x, y, k, L):
    G, f_x, f_y = ft2(g, x, y)

    freq_Xs, freq_Ys = np.meshgrid(f_x, f_y)

    k_x = freq_Xs * 2 * np.pi
    k_y = freq_Ys * 2 * np.pi

    k_z_sqr = k**2 - (k_x**2 + k_y**2)
    # Remove all the negative component, as they represent evanescent waves,
    # See Fourier Optics page 58
    np.maximum(k_z_sqr, 0, out=k_z_sqr)
    k_z = np.sqrt(k_z_sqr)

    # Propagate light by adding the phase,
    # see Fourier Optics page 74
    G *= np.exp(1j * k_z * L)

    g2, _, _ = ift2(G, f_x, f_y)
    return g2


def prop_farfield_fft(g, x, y, k, f):
    G, f_x, f_y = ft2(g, x, y)
    k_x = f_x * 2*np.pi
    k_y = f_y * 2*np.pi

    new_x = k_x * (f/k)
    new_y = k_y * (f/k)

    return G, new_x, new_y


def prop_phase_mask(g, phase_mask):
    """ g is field, mask in radians """
    return g * np.exp(1j * phase_mask)


def get_mask_diffuser_macro(g, N, M=None):
    M = M or N
    A = 2*np.pi*np.random.rand(N, M)
    A2 = cv2.resize(A, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)

    return A2


def prop_lense_mask(g, x, y, k, f):
    X, Y = np.meshgrid(x, y)
    g2 = g * np.exp(1j * (X**2+Y**2) * k/(2*f))
    return g2


def show_field(g, x, y, title='', clim=None):
    fig, ax = plt.subplots()
    I = np.abs(g)**2
    im = my_mesh(x, y, I, ax, clim=clim)
    fig.suptitle(title)
    fig.show()


def show_phase_mask(mask):
    fig, ax = plt.subplots()
    im = ax.imshow(mask, cmap='gray')
    fig.colorbar(im, ax=ax)
    fig.show()


def main():
    # From culimator
    sigma_0 = 10e-3
    Nx = 512
    Ny = 512
    Dx = sigma_0 * 10
    Dy = sigma_0 * 10
    dx = Dx / Nx
    dy = Dy / Ny
    x = np.arange(-Nx / 2, Nx / 2) * dx
    y = np.arange(-Ny / 2, Ny / 2) * dy
    X, Y = np.meshgrid(x, y)

    g = np.exp(-(X ** 2 + Y ** 2) / sigma_0 ** 2)  # Pump beam
    g = g / g.sum() * (dx ** 2)  # normalization
    wavelength = 404e-9  # [m]
    k = 2 * np.pi / wavelength  # [2pi/m] wavenumber

    # Propagation
    A = get_mask_diffuser_macro(g, 50, 50)
    g2 = prop_phase_mask(g, A)
    g3, x3, y3 = prop_farfield_fft(g2, x, y, k, 0.020)
    show_field(g, x, y, title='start')
    show_phase_mask(A)
    show_field(g3, x3, y3, title='farfield')

    print((np.abs(g)**2).sum())
    print((np.abs(g2) ** 2).sum())
    print((np.abs(g3) ** 2).sum())

    plt.show()


if __name__ == "__main__":
    main()
