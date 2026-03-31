from setuptools import setup, find_packages

setup(
    name="flood_detection_ai",
    version="0.1.0",
    description="UAV Flood Damage Instance Segmentation Pipeline",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "torchvision>=0.15",
        "timm>=0.9.12",
        "torch-geometric>=2.3",
        "scikit-image>=0.21",
        "pycocotools>=2.0.6",
        "opencv-python>=4.8",
        "matplotlib>=3.7",
        "pyyaml>=6.0",
        "tqdm>=4.65",
        "numpy>=1.24",
        "scipy>=1.11",
        "albumentations>=1.3.1",
    ],
    extras_require={
        "dev": ["pytest>=7.4", "jupyter>=1.0", "ipywidgets>=8.0"],
    },
)
