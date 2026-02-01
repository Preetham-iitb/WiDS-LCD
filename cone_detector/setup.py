from setuptools import setup

package_name = 'cone_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='your@email.com',
    description='LiDAR-only cone detection',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'cone = cone_detector.cone:main',
        ],
    },
)
