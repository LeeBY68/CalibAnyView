"""Package CalibAnyView and the runtime dependencies bundled with it."""

from pathlib import Path

from setuptools import find_namespace_packages, setup


roots = {
    "calibanyview": "src",
    "geocalib": "thirdparty/GeoCalib",
    "siclib": "thirdparty/GeoCalib",
    "anycalib": "thirdparty/AnyCalib",
}
packages = []
package_dir = {}
for name, root in roots.items():
    package_dir[name] = str(Path(root) / name)
    packages += find_namespace_packages(root, include=(name, f"{name}.*"),
                                        exclude=("*.configs",))

setup(packages=packages, package_dir=package_dir)
