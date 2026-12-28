from setuptools import find_packages, setup

setup(
    name="tatbot_bridge",
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/tatbot_bridge']),
        ('share/tatbot_bridge', ['package.xml']),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="hu-po",
    maintainer_email="hello@tatbot.ai",
    description="zenoh and ROS: overhead constellation, head, body, and EE tracking on the tatbot bus.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
            'bridge = tatbot_bridge.node:main',
            'page_watch = tatbot_bridge.watch:main',
            'arm_state = tatbot_bridge.arm_state_node:main',
            'overhead_log = tatbot_bridge.overhead_log_node:main',
        ]},
)
