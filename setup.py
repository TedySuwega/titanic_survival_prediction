"""
Setup configuration for titanic_survival_prediction package
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="titanic-survival-prediction",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Machine Learning project for predicting Titanic passenger survival",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/titanic-survival-prediction",
    packages=find_packages(include=["src", "src.*", "app", "app.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.12",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "train-titanic=scripts.train_model:main",
        ],
    },
)

