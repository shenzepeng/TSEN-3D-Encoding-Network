from setuptools import find_packages, setup

setup(
    name="tsen",
    version="0.1.0",
    description="TSEN: Tri-dimensional Stereo Encoding Network for Medical Image Analysis",
    author="TSEN authors",
    license="MIT",
    packages=find_packages(include=["tsen", "tsen.*"]),
    python_requires=">=3.8",
)
