from setuptools import setup

package_name = 'ros2_project_sc23r2a'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sc23r2a',
    maintainer_email='sc23r2a@leeds.ac.uk',
    description='ROS2 Project - Intelligent Systems and Robotics',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'robot_controller = ros2_project_sc23r2a.robot_controller:main',
        ],
    },
)
