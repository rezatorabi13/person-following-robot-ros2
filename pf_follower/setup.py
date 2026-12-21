from glob import glob

from setuptools import setup

package_name = "pf_follower"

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
    description="State machine that drives Nav2 toward the target person.",
    license="AGPL-3.0-only",
    entry_points={"console_scripts": ["follower = pf_follower.follower_node:main"]},
)
