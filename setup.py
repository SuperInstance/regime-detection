"""Setup for conservation-regime package."""

from setuptools import setup, find_packages

setup(
    name="conservation-regime",
    version="0.1.0",
    description="Unified regime change detection via graph conservation ratio",
    long_description=open("README.md").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="SuperInstance",
    author_email="noreply@superinstance.com",
    url="https://github.com/SuperInstance/regime-detection",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.19.0",
    ],
    extras_require={
        "test": ["pytest>=6.0"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
