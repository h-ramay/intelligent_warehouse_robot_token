"""
setup.py — intelligent_warehouse_robot
Leeds Beckett University | Intelligent Systems & Robotics (Level 7)
"""

from setuptools import find_packages, setup
import os
from glob import glob

PACKAGE_NAME = 'intelligent_warehouse_robot'

setup(
    name=PACKAGE_NAME,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        # Ament resource index
        ('share/ament_index/resource_index/packages',
         ['resource/' + PACKAGE_NAME]),
        # package.xml
        ('share/' + PACKAGE_NAME, ['package.xml']),
        # Launch files
        (os.path.join('share', PACKAGE_NAME, 'launch'),
         glob('intelligent_warehouse_robot/launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Leeds Beckett University',
    maintainer_email='student@leedsbeckett.ac.uk',
    description='Intelligent warehouse navigation robot using ROS2 Jazzy and Q-Learning',
    license='Academic Use Only',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sensor_fusion_node  = intelligent_warehouse_robot.sensor_fusion_node:main',
            'rl_navigation_node  = intelligent_warehouse_robot.rl_navigation_node:main',
            'safety_monitor_node = intelligent_warehouse_robot.safety_monitor_node:main',
        ],
    },
)
