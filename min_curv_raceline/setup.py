import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'min_curv_raceline'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # install config/*.yaml into share/min_curv_raceline/config
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='roboracer',
    maintainer_email='jacob.bau04@gmail.com',
    description='Offline minimum-curvature raceline + speed profile generator (QP path, forward-backward velocity).',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'min_curv_raceline = min_curv_raceline.min_curv_raceline:main'
        ],
    },
)
