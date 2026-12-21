from glob import glob

from setuptools import setup

package_name = "pf_bringup"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="person-following-robot-ros2",
    description="Simulation bringup for the person-following robot.",
    license="AGPL-3.0-only",
)
