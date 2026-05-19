from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="XAU Multi-TF Volatility Forecasting Engine",
    version="0.1.0",
    author="vxidalira",
    packages=find_packages(),
    install_requires=requirements,
    )


#pip install -e .