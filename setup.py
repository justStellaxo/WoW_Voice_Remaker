"""Install the same catalogs used by the source checkout and the Electron bundle."""

from setuptools import find_packages, setup

assets = {
    "wow_voice_remaker._data.recipes": "recipes",
    "wow_voice_remaker._data.fixtures.bakeoff_eval": "fixtures/bakeoff_eval",
}
setup(
    packages=[*find_packages(where="src"), *assets],
    package_dir={"": "src", **assets},
    package_data={package: ["*.json"] for package in assets},
)
