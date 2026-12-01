from setuptools import setup, find_packages

setup(
    name="matcher",
    version="0.1.0",
    description="Fuzzy name matching with exact, Jaccard, Levenshtein, and tf-idf scorers",
    packages=find_packages(exclude=["tests", "tests.*"]),
    python_requires=">=3.9",
    install_requires=[
        "scikit-learn",
        "numpy",
        "matplotlib",
        "levenshtein",
    ],
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "matcher=matcher.bin.main:main",
        ],
    },
)