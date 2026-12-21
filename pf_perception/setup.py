from glob import glob

from setuptools import setup

package_name = "pf_perception"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="person-following-robot-ros2",
    description="Person perception: YOLO26-pose, BoT-SORT, RGB-D 3D localization, gesture registration.",
    license="AGPL-3.0-only",
    entry_points={"console_scripts": ["perception = pf_perception.perception_node:main"]},
)
