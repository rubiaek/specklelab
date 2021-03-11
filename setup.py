import setuptools

setuptools.setup(
    name="specklelab",
    version="1.0",
    packages=setuptools.find_packages(),
    install_requires=['numpy', 'scipy', 'matplotlib', 'uncertainties', 'opencv-python'],
    scripts=['opticallab/projects/ronen/less_important/show_scan_result.py']
)
